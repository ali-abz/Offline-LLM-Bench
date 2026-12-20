"""CLI for inventory, benchmark execution, and offline reporting."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import fnmatch
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import subprocess
import tempfile
import threading
import time
import urllib.error

from uuid import uuid4

from . import compatibility, decision, hardware, persian, planning, matched, retrieval as search
from .image_decision import IMAGE_SCOPES
from .inventory import scan
from .runtime import Worker, WorkerError, WorkloadUnavailable
from .quality import FEW, PAIRED, ZERO, quality_shortlist, run_quality
from .workloads import DOCUMENTS, LONG, QUERIES, SHORT

SCHEMA = 1
VERSION = "performance-v2"
ERRORS = (OSError, ValueError, KeyError, TypeError, WorkerError)


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def with_settings(args):
    planning.apply_preset(args)
    speed = not args.quality if args.speed is None else args.speed
    return {"top": getattr(args, "top", 1), "smoke": getattr(args, "smoke", False),
            "challenge": not getattr(args, "basic_retrieval", False),
            "mode": args.mode, "context": args.context, "tokens": args.tokens, "batch": args.batch,
            "threads": args.threads, "consecutive": args.consecutive if speed else 0,
            "independent": args.independent if speed else 0, "speed": speed,
            "reserve_bytes": int(args.reserve_gib * hardware.GIB), "timeout": args.timeout,
            "retry_truncated": getattr(args, "retry_truncated", False),
            "disable_thinking": getattr(args, "disable_thinking", False),
            "json_tokens": getattr(args, "json_tokens", None),
            "reasoning_tokens": getattr(args, "reasoning_tokens", None),
            "quality": args.quality, "code_tokens": args.code_tokens, "quality_profile": args.quality_profile,
            "quality_scope": args.quality_scope, "include_persian": getattr(args, "persian", False),
            "gpu_layers": args.gpu_layers, "gpu_reserve_bytes": args.gpu_reserve_mib * hardware.MIB}


def model_hash(model, check_cancel):
    aggregate = hashlib.sha256()
    for path in model["paths"]:
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            while chunk := stream.read(1024 * 1024):
                check_cancel()
                digest.update(chunk)
        aggregate.update(digest.digest())
    return aggregate.hexdigest()


def performance(worker, task, workloads, on_start=None):
    for name, payload in workloads:
        inputs = ([decision.prompt_text(payload)] if task == "decision" else
                  [payload] if task == "generation" else payload)
        if on_start is not None:
            on_start(workload=name, task=task, prompt=inputs[0][:440], inputs=len(inputs))
        try:
            if task == "generation":
                if name.endswith("-long"):
                    payload, records = planning.fit_long(worker, payload)
                    inputs = [payload]
                result = worker.complete(payload)
                if name.endswith("-long"):
                    result["prompt_records"] = records
                preview = result.get("output", "")[:12000]
            elif task == "decision":
                result = decision.decide(worker, payload)
                preview = result.get("selected") or result.get("output") or ""
            else:
                result = worker.embed(payload)
                preview = ""
        except WorkloadUnavailable as exc:
            yield name, {"status": "skipped", "reason": str(exc), "inputs": inputs}, ""
        else:
            yield name, {"status": "completed", "inputs": inputs, **result}, preview


def embed_batches(worker, texts):
    vectors = []
    for start in range(0, len(texts), 16):
        inputs = texts[start:start + 16]
        batch = planning.transient(worker, lambda: worker.embed(inputs, keep_vectors=True))["vectors"]
        if len(batch) != len(inputs) or any(len(v) != len((vectors or batch)[0]) for v in batch):
            raise WorkerError("embedding dimensions or count changed between batches")
        vectors.extend(search.unit(v) for v in batch)
    return vectors


def retrieval(worker, language=None):
    localized = language == persian.LANGUAGE
    documents, fixtures = (persian.DOCUMENTS, persian.QUERIES) if localized else (DOCUMENTS, QUERIES)
    smoke = getattr(worker, "settings", {}).get("smoke", False)
    if smoke:
        prompt, expected = fixtures[0]
        documents = [documents[expected], documents[(expected+1) % len(documents)]]
        fixtures = [(prompt, 0)]
    texts = [*documents, *(query for query, _ in fixtures)]
    vectors = embed_batches(worker, texts)
    import math
    ranks = []
    queries = []
    top_k = 5 if localized else 3
    for query, (prompt, expected) in zip(vectors[len(documents):], fixtures, strict=True):
        scores = [sum(a*b for a,b in zip(query, vector, strict=True)) for vector in vectors[:len(documents)]]
        if max(scores)-min(scores) < 1e-10:
            raise WorkerError("All documents have identical embedding similarity")
        order = sorted(range(len(documents)), key=lambda i: (-scores[i], i == expected))
        rank = order.index(expected) + 1
        ranks.append(rank)
        queries.append({"prompt": prompt, "expected": documents[expected], "rank": rank,
                        "top": [documents[index] for index in order[:top_k]],
                        **({"language": language, "top_scores": [scores[index] for index in order[:top_k]]} if localized else {})})
    return {"suite": "retrieval-fa-v3" if localized else "retrieval-v2", "scope": "smoke" if smoke else "full",
            **({"language": language, "recall_at_1": ranks.count(1) / len(ranks),
                "recall_at_5": sum(r <= 5 for r in ranks) / len(ranks),
                "ndcg_at_5": sum(1 / math.log2(r + 1) for r in ranks if r <= 5) / len(ranks)} if localized else {}),
            "ranks": ranks, "cases": len(ranks), "recall_at_3": sum(rank <= 3 for rank in ranks) / len(ranks),
            "mrr": sum(1 / rank for rank in ranks) / len(ranks), "document_count": len(documents),
            "tie_break": "relevant document last among ties", "documents": documents, "queries": queries}


@contextmanager
def worker_lock():
    """Prevent competing CLI workers owned by this user on the same host."""
    scope = hashlib.sha256(str(Path.home()).encode()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"llmbench-{scope}.lock"
    if sys.platform == "win32":
        import msvcrt
        with path.open("ab+") as stream:
            if stream.tell() == 0:
                stream.write(b"0")
                stream.flush()
            stream.seek(0)
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise ValueError("another benchmark is running as this user") from exc
            yield
    else:
        import fcntl
        with path.open("ab") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("another benchmark is running as this user") from exc
            yield


def bench(args):
    settings = with_settings(args)
    cancel_file = Path(args.cancel_file).resolve() if args.cancel_file else None
    stdout_lock = threading.Lock()

    def check_cancel():
        if cancel_file is not None and cancel_file.exists():
            raise KeyboardInterrupt

    def emit(event, message=None, **data):
        if args.events:
            with stdout_lock:
                print(json.dumps({"event": event, **data}, ensure_ascii=True), flush=True)
        elif message:
            print(message, flush=True)

    check_cancel()
    if not settings["speed"] and not settings["quality"]:
        raise ValueError("enable speed tests or quality tests")
    if settings["quality_scope"] == "shortlist" and not settings["quality"]:
        raise ValueError("the Quick-to-full mode requires quality tests")
    if settings["quality_scope"] in IMAGE_SCOPES and (not settings["quality"] or settings["speed"]):
        raise ValueError("image decision modes require quality tests with speed tests off")
    if settings["speed"] and not (settings["consecutive"] or settings["independent"]):
        raise ValueError("choose at least one speed repetition")
    if settings["threads"] > (os.cpu_count() or 1):
        raise ValueError("requested CPU thread count exceeds the host logical core count")
    runtime = hardware.find_runtime(args.runtime)
    if not runtime:
        raise ValueError("llama-server not found; supply --runtime /path/to/llama-server")
    version = compatibility.version(runtime)
    if not version:
        raise ValueError("could not identify llama-server build")
    gpu = hardware.cuda_device(runtime) if args.mode != "cpu" else None
    if args.mode != "cpu" and gpu is None:
        raise ValueError("llama-server did not expose a CUDA device with readable VRAM telemetry")
    if gpu is not None:
        settings["gpu"] = gpu
    emit("inventory_check")
    models = scan(args.directory, check_cancel)
    if args.model or args.model_id:
        models = [model for model in models if model["id"] in args.model_id
                  or any(fnmatch.fnmatchcase(model["id"], term) for term in args.model)]
    if not set(args.model_id).issubset(model["id"] for model in models):
        raise ValueError("one or more selected model files are no longer in the inventory")
    check_cancel()
    if not models:
        raise ValueError("no GGUF model entries matched")
    output = Path(args.out).resolve()
    if getattr(args, "preflight_only", False):
        print(json.dumps(planning.preflight(models, settings, version, output, model_hash, check_cancel), ensure_ascii=False))
        return 0
    output.mkdir(parents=True, exist_ok=True)
    file = output / "run.json"
    resume = getattr(args, "resume", False)
    if file.exists() and not resume:
        raise ValueError(f"{file} already exists; choose a fresh output directory")
    run = {"schema": SCHEMA, "run_id": uuid4().hex, "workload_version": VERSION, "started_utc": datetime.now(timezone.utc).isoformat(),
           "hardware": hardware.inventory(), "runtime": version, "runtime_path": str(Path(runtime).resolve()), "settings": settings, "models": []}
    run.update(revision=planning.REVISION, selection=[m["id"] for m in models])
    if resume:
        saved = json.loads(file.read_text(encoding="utf-8"))
        planning.validate_resume(saved, run, models, model_hash, check_cancel)
        run = saved
        run.pop("finished_utc", None)
        run.setdefault("resumed_utc", []).append(datetime.now(timezone.utc).isoformat())
    atomic_json(file, run)
    groups = [["first_on_worker"] + ["resident"] * (settings["consecutive"] - 1)] if settings["consecutive"] else []
    groups += [["independent"] for _ in range(settings["independent"])]
    if not settings["speed"]:
        groups = [[]]  # One model load for the quality suite, with no speed requests.

    def benchmark_model(model, model_index, found, stage_groups, stage_index, stage=None):
        completing = stage == "full"
        emit("model_started", model["id"], model=model["id"], index=stage_index, stage=stage)
        worker = None
        try:
            check_cancel()
            estimate, reason = hardware.admission(model, settings | {"runtime_version": version}, hardware.memory()["available"], hardware.refresh_cuda(gpu))
            found["estimate_bytes"] = estimate
            if not reason and not settings["speed"] and model["task"] == "generation" and not model.get("chat_template"):
                reason = "quality requires a native chat template"
            if reason:
                unsupported = compatibility.incompatibility(model, version)
                found.update(status="unsupported" if unsupported else "skipped", reason=reason)
                emit("notice", f"  {found['status']}: {reason}", message_text=reason)
                return
            emit("model_fingerprinting", estimate_bytes=estimate, size_bytes=model["size_bytes"])
            fingerprint = model_hash(model, check_cancel)
            if completing and fingerprint != found["sha256"]:
                raise WorkerError("model file changed after Quick screening")
            found["sha256"] = fingerprint
            duplicate = next((other for other in run["models"][:model_index-1]
                              if other.get("sha256") == fingerprint and other["status"] in {"completed", "partial"}
                              and other["metadata"].get("task") == model.get("task")
                              and other["metadata"].get("vision_projector") == model.get("vision_projector")), None)
            if duplicate:
                found.update(status="skipped", reason="Identical model already measured: " + duplicate["metadata"]["id"])
                return
            if settings["quality_scope"] in IMAGE_SCOPES:
                projector = Path(model["paths"][0]).with_name(model["vision_projector"]["name"])
                found["projector_sha256"] = model_hash({"paths": [projector]}, check_cancel)
            repetition_index = 0
            finished = {(r["repeat"], r["workload"]) for r in found["runs"] if r.get("status") == "completed"}
            for group_index, group in enumerate(stage_groups, 1):
                worker_index = len(found["workers"]) + 1
                check_cancel()
                planned = found.get("requested_gpu_layers")
                worker_settings = settings if planned is None else settings | {"gpu_layers": planned}
                if stage == "quick" or settings["quality_scope"] == "quick":
                    worker_settings = worker_settings | {"resume_screen": True}
                live_gpu = hardware.refresh_cuda(gpu)
                estimate, reason = hardware.admission(model, worker_settings, hardware.memory()["available"], live_gpu)
                if reason:
                    raise WorkerError(reason)
                if settings["mode"] == "hybrid" and planned is None:
                    planned = hardware.hybrid_layer_plan(model, settings, estimate, live_gpu)
                    found["requested_gpu_layers"] = planned
                    worker_settings = worker_settings | {"gpu_layers": planned}
                log = output / f"model-{model_index:03}-worker-{worker_index:02}.log"
                emit("worker_loading", worker=group_index, workers=len(stage_groups), gpu_layers=planned)
                worker = Worker(runtime, model, worker_settings, log, cancel_file=cancel_file,
                                telemetry=(lambda sample: emit("telemetry", **sample)) if args.events else None,
                                preview=(lambda text: emit("output_preview", text=text)) if args.events else None)
                try:
                    with worker:
                        worker_data = {**worker.placement, "load_s": worker.load_seconds, "log": log.name}
                        found["workers"].append(worker_data)
                        emit("worker_ready", **worker_data)
                        workloads = {
                            "generation": [("generation-short", SHORT), ("generation-long", LONG)],
                            "embedding": [("embedding-single", DOCUMENTS[:1]), ("embedding-batch", DOCUMENTS)],
                        }.get(model["task"])
                        if model["task"] == "decision":
                            workloads = decision.speed_workloads()
                        if settings["include_persian"] and group:
                            if model["task"] == "decision":
                                workloads += decision.speed_workloads(persian.LANGUAGE)
                            elif model["task"] == "generation":
                                workloads += [("generation-fa-short", persian.SHORT), ("generation-fa-long", persian.LONG)]
                            else:
                                workloads += [("embedding-fa-single", list(persian.DOCUMENTS[:1])),
                                              ("embedding-fa-batch", list(persian.DOCUMENTS[:16]))]
                        for repetition in group:
                            worker.phase = "performance"
                            repetition_index += 1
                            pending = [(n,p) for n,p in workloads if (repetition_index,n) not in finished]
                            if not pending:
                                continue
                            check_cancel()
                            emit("repeat_started", repeat=repetition_index,
                                 repeats=settings["consecutive"] + settings["independent"], phase=repetition)
                            def workload_started(**fields):
                                emit("workload_started", repeat=repetition_index,
                                     repeats=settings["consecutive"] + settings["independent"], **fields)

                            for name, metrics, preview in performance(worker, model["task"], pending, workload_started):
                                found["runs"] = [r for r in found["runs"] if (r["repeat"],r["workload"]) != (repetition_index,name)]
                                found["runs"].append({"workload": name, "phase": repetition, "repeat": repetition_index,
                                                      "worker": worker_index, **metrics})
                                atomic_json(file, run)
                                visible = {key: value for key, value in metrics.items() if key not in {"inputs", "output"}}
                                emit("measurement", workload=name, preview=preview, repeat=repetition_index, **visible)
                            atomic_json(file, run)
                        if group_index == len(stage_groups) and settings["quality"]:
                            worker.phase = "quality"
                            emit("quality_started", task=model["task"], stage=stage)
                            try:
                                if model["task"] == "embedding":
                                    suites = [("quality", None)]
                                    if settings["include_persian"]:
                                        suites.append(("persian_quality", persian.LANGUAGE))
                                    for field, language in suites:
                                        if "mrr" in found.get(field, {}):
                                            continue
                                        try:
                                            if language:
                                                emit("quality_started", task="embedding", language=language)
                                            found[field] = retrieval(worker, language) if language else retrieval(worker)
                                            emit("retrieval_result", **found[field])
                                        except ERRORS as exc:
                                            found[field] = {"error": error_message(exc)}
                                        atomic_json(file, run)
                                        worker.check()
                                    if settings["challenge"] and not settings["smoke"] and not found.get("challenge", {}).get("directions"):
                                        emit("notice", message_text="Running retrieval challenge")
                                        try:
                                            found["challenge"] = search.challenge(worker, settings["include_persian"], embed_batches)
                                        except ERRORS as exc:
                                            found["challenge"] = {"error": error_message(exc)}
                                        worker.check()
                                else:
                                    def checkpoint(quality, *, field="quality"):
                                        found[field] = quality
                                        atomic_json(file, run)
                                        count = len(quality["cases"])
                                        last = quality["cases"][-1]
                                        label = "Persian quality" if last.get("language") == persian.LANGUAGE else "quality"
                                        message = f"  {label}: {count}/{quality['total']} cases processed" if count % 8 == 0 else None
                                        if "retry" in last:
                                            retry = last["retry"]
                                            emit("retry_result", reason=retry.get("reason"), passed=retry.get("passed"),
                                                 preview=retry.get("output", "")[:12000], executed=retry["executed"])
                                            return
                                        preview = last.get("output") or last.get("selected") or ""
                                        if "probabilities" in last:
                                            preview += "\n" + json.dumps(last["probabilities"], indent=2)
                                        emit("quality_progress", message, cases=count, total=quality["total"],
                                             passed=quality["passed"], category=last["category"],
                                             profile=last["profile"],
                                             **({"language": last["language"]} if "language" in last else {}),
                                             case_passed=last["passed"], executed=last["executed"],
                                             scored=quality["executed"], skip_kind=last.get("skip_kind"),
                                             reason=last.get("reason"), preview=preview[:12000],
                                             reference=last["reference"])

                                    start_case = (lambda **case: emit("quality_case_started", **case)) if args.events else None
                                    if model["task"] == "decision":
                                        scope = settings["quality_scope"]
                                        suites = (("quality", "full"), ("image_quality", "image")) if scope == "both" else (
                                            ("quality", scope),
                                        )
                                        for language in ((None, persian.LANGUAGE) if settings["include_persian"] else (None,)):
                                            for field, decision_scope in suites:
                                                target = f"persian_{field}" if language else field
                                                try:
                                                    found[target] = decision.run_quality(
                                                        worker, partial(checkpoint, field=target), start_case,
                                                        scope=decision_scope, language=language, previous=found.get(target))
                                                except ERRORS as exc:
                                                    found.setdefault(target, {})["error"] = error_message(exc)
                                                worker.check()
                                    else:
                                        found["quality"] = run_quality(
                                            worker, model, checkpoint, start_case,
                                            previous=found.get("quality") if found.get("quality", {}).get("cases") else None,
                                        )
                                        if settings["include_persian"]:
                                            try:
                                                found["persian_quality"] = run_quality(
                                                    worker, model, partial(checkpoint, field="persian_quality"), start_case,
                                                    previous=found.get("persian_quality") if found.get("persian_quality", {}).get("cases") else None,
                                                    suite=persian.GENERATION)
                                            except ERRORS as exc:
                                                found.setdefault("persian_quality", {})["error"] = error_message(exc)
                                            if not settings["smoke"] and (not completing or found.get("matched_quality", {}).get("error") or not found.get("matched_quality", {}).get("cases")):
                                                try:
                                                    old = found.get("matched_quality", {})
                                                    found["matched_quality"] = run_quality(
                                                        worker, model, partial(checkpoint, field="matched_quality"), start_case,
                                                        previous=old if old.get("cases") else None, suite=matched.VERSION)
                                                except ERRORS as exc:
                                                    found.setdefault("matched_quality", {})["error"] = error_message(exc)
                            except ERRORS as exc:
                                found.setdefault("quality", {})["error"] = error_message(exc)
                        worker.check()
                        emit("worker_unloading")
                finally:
                    if len(found["workers"]) < worker_index:
                        found["workers"].append({"log": log.name})
                    found["workers"][worker_index - 1]["telemetry"] = worker.samples
                    retries = getattr(worker, "transport_retries", 0)
                    if type(retries) is int:
                        found["workers"][worker_index - 1]["transport_retries"] = retries
                    atomic_json(file, run)
            quality = found.get("quality", {})
            measured = any(row.get("status") == "completed" for row in found["runs"])
            if completing and (quality.get("scope") != "full" or len(quality["cases"]) != quality["total"]):
                raise WorkerError(quality.get("error", "the full quality suite did not finish"))
            if settings["quality_scope"] == "both":
                missing = [label for field, label in (("quality", "Text"), ("image_quality", "Image"))
                           if not found.get(field, {}).get("executed")]
                if missing:
                    raise WorkerError(f"{' and '.join(missing)} decision suite returned no scored cases")
            localized = [found.get(field, {}) for field in ("persian_quality", "persian_image_quality")]
            if (measured or quality.get("executed", 0) or "mrr" in quality
                    or any(suite.get("executed", 0) or "mrr" in suite for suite in localized)):
                found["status"] = "completed"
                compatibility.completion(found)
            else:
                found.update(status="skipped", reason=quality.get("error") or
                             "no selected workload completed with the requested settings")
        except KeyboardInterrupt:
            found.update(status="aborted", reason="cancelled by user")
            run["finished_utc"] = datetime.now(timezone.utc).isoformat()
            raise
        except ERRORS as exc:
            found.update(status="aborted" if (worker and worker.abort) else "failed",
                         reason=error_message(exc))
            emit("notice", f"  {found['status']}: {found['reason']}", message_text=found["reason"])
        finally:
            if completing:
                quality = found.get("quality", {})
                status = found["status"]
                if status == "completed" and quality["executed"] != quality["total"]:
                    status = "incomplete"
                run["shortlist"]["finalists"][model["id"]] = status
            atomic_json(file, run)
            emit("model_finished", index=stage_index, status=found["status"], reason=found.get("reason"))

    emit("run_started", models=len(models))
    started = time.monotonic()
    processed = 0
    screening = settings["quality_scope"] == "shortlist"
    for model_index, model in enumerate(models, 1):
        found = {"metadata": {key: value for key, value in model.items() if key != "paths"},
                 "status": "pending", "runs": [], "workers": []}
        if model_index <= len(run["models"]):
            found = run["models"][model_index-1]
            if (found["status"] == "completed"
                    or (found["status"] == "skipped" and found.get("reason", "").startswith("Identical model"))
                    or (screening and model["id"] in run.get("shortlist", {}).get("finalists", {}))):
                continue
            found.pop("reason", None)
        else:
            run["models"].append(found)
        benchmark_model(model, model_index, found, groups, model_index, stage="quick" if screening else None)
        processed += 1
        if model_index < len(models):
            emit("eta", seconds=round((time.monotonic()-started)/processed*(len(models)-model_index)))

    if screening:
        shortlist = run.get("shortlist") or quality_shortlist(run["models"], settings["quality_profile"],
                                                               settings["top"], settings["include_persian"])
        run["shortlist"] = shortlist
        atomic_json(file, run)
        finalists = shortlist["finalists"]
        emit("shortlist_selected", f"  Quick screening selected {len(finalists)} finalists",
             models=list(finalists), rankings=shortlist["rankings"])
        stage_index = 0
        for model_index, (model, found) in enumerate(zip(models, run["models"], strict=True), 1):
            if model["id"] in finalists:
                stage_index += 1
                if finalists[model["id"]] != "completed":
                    found.pop("reason", None)
                    benchmark_model(model, model_index, found, [[]], stage_index, stage="full")

    run["finished_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(file, run)
    emit("run_finished", str(file), path=str(file))
    return 0 if all(model["status"] in {"completed", "skipped"} for model in run["models"]) else 1


def error_message(exc):
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}: {exc.read(2048).decode('utf-8', 'replace')}"
    return str(exc)


def positive(value):
    integer = int(value)
    if integer <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return integer


def nonnegative(value):
    integer = int(value)
    if integer < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return integer


def layer_setting(value):
    return "auto" if value.lower() == "auto" else positive(value)


def main():
    parser = argparse.ArgumentParser(prog="llmbench")
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("scan", help="inventory GGUFs and check memory eligibility")
    listing.add_argument("directory")
    listing.add_argument("--json", action="store_true")
    host = sub.add_parser("hardware", help="show host resources and the detected runtime")
    host.add_argument("--runtime")
    listing.add_argument("--runtime")
    run = sub.add_parser("run", help="benchmark selected GGUF models in sequence")
    run.add_argument("directory")
    run.add_argument("--model", default=[], action="append", help="glob relative to the model directory; repeat to select more")
    run.add_argument("--model-id", default=[], action="append", help="exact model id from scan --json; may be repeated")
    run.add_argument("--events", action="store_true", help="stream machine-readable JSON events")
    run.add_argument("--cancel-file", help="stop cleanly if this file appears")
    run.add_argument("--runtime")
    run.add_argument("--out", required=True)
    run.add_argument("--preset", choices=["custom", *planning.PRESETS], default="custom")
    run.add_argument("--top", choices=(1,3,5), type=int, default=1, help="Shortlist per metric, including cutoff ties")
    run.add_argument("--preflight-only", action="store_true", help="Check selection without loading any model")
    run.add_argument("--resume", action="store_true", help="Continue the original run with identical settings")
    run.add_argument("--basic-retrieval", action="store_true", help="Skip the matched retrieval challenge")
    for command in (listing, run):
        command.add_argument("--mode", choices=["cpu", "gpu", "hybrid"], default="cpu")
        command.add_argument("--context", type=positive, default=4096)
        command.add_argument("--tokens", type=positive, default=128)
        command.add_argument("--batch", type=positive, default=512)
        command.add_argument("--reserve-gib", type=float, default=3)
        command.add_argument("--gpu-layers", type=layer_setting, default="auto",
                             help="hybrid CUDA layers: auto (default) or a positive layer count")
        command.add_argument("--gpu-reserve-mib", type=positive, default=512, help="VRAM headroom in MiB")
    run.add_argument("--threads", type=positive, default=min(8, os.cpu_count() or 1))
    run.add_argument("--consecutive", type=nonnegative, default=2)
    run.add_argument("--independent", type=nonnegative, default=2)
    run.add_argument("--timeout", type=positive, default=180)
    run.add_argument("--quality", action=argparse.BooleanOptionalAction, default=True)
    run.add_argument("--speed", action=argparse.BooleanOptionalAction, default=None,
                     help="run throughput and latency workloads (off by default with quality, on with --no-quality)")
    prompts = run.add_mutually_exclusive_group()
    prompts.add_argument("--zero-shot", dest="quality_profile", action="store_const", const=ZERO,
                         help="run only the original quality prompts")
    prompts.add_argument("--few-shot", dest="quality_profile", action="store_const", const=FEW,
                         help="run only the quality prompts with worked examples")
    run.set_defaults(quality_profile=PAIRED)
    run.add_argument("--persian", action="store_true",
                     help="add offline Persian fixtures to the selected quality and speed workloads")
    run.add_argument("--retry-truncated", action="store_true", help="retry a capped quality answer once, keeping the original score")
    run.add_argument("--disable-thinking", action="store_true", help="request non-thinking mode for templates exposing enable_thinking")
    run.add_argument("--json-tokens", type=positive, help="override the output cap for JSON extraction")
    run.add_argument("--reasoning-tokens", type=positive, help="override the output cap for reasoning")
    run.add_argument("--code-tokens", type=positive, default=256, help="output token cap for programming quality cases")
    scopes = run.add_mutually_exclusive_group()
    scopes.add_argument("--quick-quality", dest="quality_scope", action="store_const", const="quick",
                        help="screen with 16 fixed quality questions per generation model (full suite: 48)")
    scopes.add_argument("--quick-then-full", dest="quality_scope", action="store_const", const="shortlist",
                        help="run Quick, then finish the full suite for the JSON and programming leaders, including ties")
    scopes.add_argument("--image-decisions", dest="quality_scope", action="store_const", const="image",
                        help="run 16 image decision cases on d1-2B with a local vision projector")
    scopes.add_argument("--text-and-image-decisions", dest="quality_scope", action="store_const", const="both",
                        help="run all 32 text and 16 image decision cases with one model load")
    run.set_defaults(quality_scope="full")
    gui = sub.add_parser("gui", help="open the desktop benchmark workspace")
    gui.add_argument("--models", help="initial GGUF model folder")
    gui.add_argument("--output", help="folder for new benchmark runs")
    report = sub.add_parser("report", help="rebuild an offline HTML report from one or more run directories")
    report.add_argument("inputs", nargs="+")
    report.add_argument("--out", required=True)
    inspect = sub.add_parser("inspect", help="find a report test ID in saved run data")
    inspect.add_argument("test_id")
    inspect.add_argument("inputs", nargs="*", help="run files or folders (defaults to runs and benchmark-pilot)")
    rescore = sub.add_parser("rescore", help="regrade saved answers into a new run data file")
    rescore.add_argument("input", help="saved run.json or its directory")
    rescore.add_argument("--out", required=True, help="new JSON file; existing files are preserved")
    args = parser.parse_args()
    try:
        if args.action in {"scan", "run"}:
            import math
            if not math.isfinite(args.reserve_gib) or args.reserve_gib < 1:
                raise ValueError("RAM reserve must be at least 1 GiB")
            if args.gpu_reserve_mib < 256:
                raise ValueError("VRAM reserve must be at least 256 MiB")
        if args.action == "scan":
            models = scan(args.directory)
            settings = vars(args) | {"reserve_bytes": int(args.reserve_gib * hardware.GIB),
                                     "gpu_reserve_bytes": args.gpu_reserve_mib * hardware.MIB}
            available = hardware.memory()["available"]
            binary = hardware.find_runtime(args.runtime)
            settings["runtime_version"] = compatibility.version(binary)
            gpu = hardware.cuda_device(binary) if args.mode != "cpu" else None
            for model in models:
                estimate, reason = hardware.admission(model, settings, available, gpu)
                model.update(estimate_bytes=estimate, eligibility=reason or "eligible")
                if args.mode == "hybrid" and reason is None:
                    model["planned_gpu_layers"] = hardware.hybrid_layer_plan(model, settings, estimate, gpu)
            if args.json:
                print(json.dumps(models, indent=2, ensure_ascii=False))
            else:
                print(f"{'GiB':>6}  {'Task':<10}  {'Context':>8}  Model / Admission")
                for model in models:
                    planned = model.get("planned_gpu_layers")
                    placement = f" · {planned} GPU layers" if planned is not None else ""
                    print(f"{model['size_bytes']/hardware.GIB:6.2f}  {model.get('task','-'):<10}  "
                          f"{str(model.get('context','-')):>8}  {model['id']}  |  {model['eligibility']}{placement}")
        elif args.action == "hardware":
            binary = hardware.find_runtime(args.runtime)
            print(json.dumps(hardware.inventory() | {"runtime_path": binary, "runtime_version": compatibility.version(binary), "cuda": hardware.cuda_device(binary)}, indent=2))
        elif args.action == "run":
            with worker_lock():
                return bench(args)
        elif args.action == "gui":
            try:
                from .desktop import launch
            except ModuleNotFoundError as exc:
                if exc.name == "PyQt6":
                    raise ValueError("PyQt6 is required for the desktop app. Install requirements-desktop.txt.") from exc
                raise
            return launch(args.models, args.output)
        elif args.action == "inspect":
            from .references import inspect_test
            print(json.dumps(inspect_test(args.test_id, args.inputs), ensure_ascii=False, indent=2))
        elif args.action == "rescore":
            from .rescore import rescore as regrade
            print(json.dumps(regrade(args.input, args.out), ensure_ascii=False, indent=2))
        else:
            from .report import generate
            generate(args.inputs, args.out)
            print(Path(args.out).resolve())
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"llmbench: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
