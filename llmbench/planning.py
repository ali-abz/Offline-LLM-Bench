"""Model-free planning, checkpoint compatibility, and workload sizing."""
from pathlib import Path
import shutil
import urllib.error

from . import hardware
from .runtime import WorkloadUnavailable

REVISION = "offline-p3-v1"
PRESETS = {"smoke": ("full", False), "quick": ("quick", False), "balanced": ("shortlist", False),
           "thorough": ("full", False), "performance": ("off", True)}


def apply_preset(args):
    preset = getattr(args, "preset", "custom")
    if preset in PRESETS:
        scope, args.speed = PRESETS[preset]
        args.quality = scope != "off"
        args.quality_scope = "full" if scope == "off" else scope
        args.smoke = preset == "smoke"
        if args.smoke:
            args.persian = args.retry_truncated = False
            args.quality_profile = "zero-shot"


def estimate(models, settings):
    """Planning range in seconds, using explicit throughput assumptions."""
    seconds = []
    for model in models:
        task = model.get("task")
        fa = int(settings["include_persian"])
        quick = settings["quality_scope"] in ("quick", "shortlist")
        cost = 0
        if settings["quality"]:
            if task == "generation":
                count = (16 if quick else 48) + fa * (28 if quick else 94)
                cost = count * (2 if settings["quality_profile"] == "paired" else 1) * 64
            elif task == "decision":
                cost = (16 if quick else 32 + fa*48) * 6
            else:
                cost = 300 + 900*fa
        repeats = settings["consecutive"] + settings["independent"]
        cost += repeats * 2 * (1+fa) * (settings["tokens"] if task == "generation" else 12)
        seconds.append(10 + (12 if settings["smoke"] else cost) / (20 if settings["mode"] == "cpu" else 60))
    return round(sum(seconds))


def preflight(models, settings, version, out, fingerprint, cancel):
    ram = hardware.memory()["available"]
    issues, seen, selected = [], {}, []
    for model in models:
        cancel()
        name = model["id"]
        _, reason = hardware.admission(model, settings | {"runtime_version": version}, ram, settings.get("gpu"))
        if reason:
            issues.append(f"{name} · {reason}")
            continue
        if model.get("task") == "generation" and settings["quality"] and not model.get("chat_template"):
            issues.append(f"{name} · no chat template")
            if not settings["speed"]:
                continue
        digest = fingerprint(model, cancel)
        if digest in seen:
            issues.append(f"{name} · identical to {seen[digest]}")
            continue
        seen[digest] = name
        selected.append(model)
    if settings["quality"] and any(m.get("task") == "generation" for m in selected):
        if max(settings[k] or 0 for k in ("code_tokens", "tokens", "json_tokens", "reasoning_tokens")) >= settings["context"]:
            issues.append("An output limit leaves no room for its prompt. Reduce it or increase context.")
    if settings["speed"] and settings["include_persian"] and settings["context"] < 2048:
        issues.append("Long Persian speed prompts may use fewer records to fit this context.")
    free = shutil.disk_usage(next(p for p in (out, *out.parents) if p.exists())).free
    if free < 100*1024**2:
        issues.append("Less than 100 MiB free for checkpoints and reports.")
    return dict(models=len(models), eligible=len(selected), issues=issues, disk_free=free, runtime=version,
                estimate_s=estimate(selected, settings), gpu=(settings.get("gpu") or {}).get("name"))


def config(settings):
    saved = settings.copy()
    if saved.get("gpu"):
        saved["gpu"] = {k: saved["gpu"].get(k) for k in ("device", "name", "total", "driver")}
    return saved


def validate_resume(run, current, models, fingerprint, cancel):
    if run.get("rescore") or run.get("revision") != REVISION or run.get("runtime") != current["runtime"]:
        raise ValueError("Resume requires an original checkpoint with the same suite and runtime build")
    if config(run["settings"]) != config(current["settings"]) or run.get("selection") != current["selection"]:
        raise ValueError("Resume requires the original settings and selected model files")
    if any(run["hardware"].get(k) != current["hardware"].get(k) for k in ("host", "cpu", "os")):
        raise ValueError("Resume requires the original computer")
    if len(run["models"]) > len(models):
        raise ValueError("Checkpoint inventory mismatch")
    for saved, model in zip(run["models"], models):
        if saved["metadata"]["id"] != model["id"]:
            raise ValueError("Model order changed")
        if saved.get("sha256") and fingerprint(model, cancel) != saved["sha256"]:
            raise ValueError("Model changed since checkpoint: " + model["id"])
        if saved.get("projector_sha256"):
            path = Path(model["paths"][0]).with_name(model["vision_projector"]["name"])
            if fingerprint({"paths": [path]}, cancel) != saved["projector_sha256"]:
                raise ValueError("Vision projector changed since checkpoint")


def transient(worker, request):
    """One retry for transport failures only, never for a model's answer."""
    try:
        return request()
    except (TimeoutError, ConnectionError, urllib.error.URLError) as exc:
        if isinstance(exc, urllib.error.HTTPError) and exc.code not in {408, 429, 500, 502, 503, 504}:
            raise
        worker.check()
        worker.transport_retries = getattr(worker, "transport_retries", 0) + 1
        return request()


def fit_long(worker, text):
    """Preserve the final instruction and whole records. Never truncate quality input."""
    lines = text.splitlines()
    room = worker.settings["context"] - worker.settings["tokens"]
    lo, hi = 0, len(lines)-1
    while lo < hi:
        mid = (lo+hi+1)//2
        if worker.token_count("\n".join(lines[:mid]+lines[-1:])) <= room:
            lo = mid
        else:
            hi = mid-1
    if not lo:
        raise WorkloadUnavailable("No complete record fits the long prompt")
    return "\n".join(lines[:lo]+lines[-1:]), lo
