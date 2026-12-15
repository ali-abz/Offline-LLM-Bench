"""Match zero-shot and few-shot responses without mixing benchmark settings."""
import json

from .quality import FEW, PAIRED, ZERO, fixtures


def matching_key(run, quality, identity):
    settings = dict(run["settings"])
    settings.pop("few_shot", None)
    settings.pop("quality_profile", None)
    settings.setdefault("speed", True)
    settings.setdefault("quality_scope", "full")
    if settings.get("mode") != "hybrid":
        settings.pop("gpu_layers", None)
    if "gpu" in settings:
        device = settings["gpu"]
        settings["gpu"] = {key: device.get(key) for key in ("device", "name", "driver", "total")}
    host = run["hardware"]
    return json.dumps([host.get("host"), host.get("os"), host.get("cpu"), host.get("architecture"),
                       run.get("runtime"), run.get("workload_version"), settings, identity, quality.get("suite"),
                       quality.get("grader", "grading-v1"), quality.get("scope", settings["quality_scope"])],
                      sort_keys=True)


def checks(case):
    return sum(row["passed"] for row in case.get("checks", []))


def case_comparison(zero, few):
    change = "Unscored"
    if zero and few and zero.get("executed") and few.get("executed"):
        if zero["passed"] != few["passed"]:
            change = "Fail → pass" if few["passed"] else "Pass → fail"
        elif not zero["passed"]:
            fields = tuple(case.get("content_fields_passed", case.get("fields_passed", 0)) for case in (zero, few))
            parsed = (bool(zero.get("json")), bool(few.get("json")))
            schema = (bool(zero.get("schema")), bool(few.get("schema")))
            code = (checks(zero), checks(few))
            before = (fields[0], schema[0], parsed[0], code[0], bool(zero.get("content_passed")))
            after = (fields[1], schema[1], parsed[1], code[1], bool(few.get("content_passed")))
            moved = {1 if new > old else -1 for old, new in zip(before, after, strict=True) if old != new}
            change = {frozenset({1}): "Partial improvement", frozenset({-1}): "Partial regression",
                      frozenset({-1, 1}): "Mixed partial changes"}.get(frozenset(moved), "Still failed")
        else:
            change = "Still passed"
    return {"id": (zero or few)["id"], "category": (zero or few)["category"],
            "change": change, "zero": zero, "few": few}


def compare(run, model, zero, few_run, few, variant, planned=None):
    left = {(case["id"], case["category"]): case for case in zero}
    right = {(case["id"], case["category"]): case for case in few}
    cases = []
    for key in sorted(left.keys() | right.keys() | (planned or set())):
        old, new = left.get(key), right.get(key)
        if old is None and new is None:
            cases.append({"id": key[0], "category": key[1], "change": "Unscored", "zero": None, "few": None})
        elif old and new and old.get("task", old.get("prompt")) != new.get("task", new.get("prompt")):
            cases.append({"id": key[0], "category": key[1], "change": "Unscored", "zero": old, "few": new,
                          "reason": "The original task differs between attempts."})
        else:
            cases.append(case_comparison(old, new))
    quality = model["quality"]
    name = model["metadata"]["id"]
    cohort = matching_key(run, quality, variant)
    settings = run["settings"]
    return {"name": name, "host": run["hardware"]["host"], "mode": run["settings"]["mode"],
            "context": run["settings"]["context"], "suite": quality.get("suite"), "variant": variant,
            "scope": quality.get("scope", settings.get("quality_scope", "full")),
            "grader": quality.get("grader", "grading-v1"),
            "cohort": cohort, "sha256": model["sha256"], "tokens": settings.get("tokens"),
            "code_tokens": settings.get("code_tokens"),
            "zero_at": run.get("started_utc"), "few_at": few_run.get("started_utc"), "cases": cases}


def paired_comparisons(runs):
    buckets, pairs = {}, []
    for run in runs:
        for model in run["models"]:
            if model["metadata"].get("task") == "decision":
                continue
            quality = model.get("quality") or {}
            profile = quality.get("prompt_profile", ZERO)
            if not model.get("sha256") or not isinstance(quality.get("cases"), list):
                continue
            if profile == PAIRED:
                _, variant = quality.get("profiles", [ZERO, FEW])
                suite = quality.get("suite")
                question_ids = set(quality.get("question_ids", range(1, quality.get("questions", 0) + 1)))
                planned = {(i, category) for i, (category, _, _) in enumerate(fixtures(suite), 1)
                           if i in question_ids}
                pairs.append(compare(run, model, [c for c in quality["cases"] if c.get("profile") == ZERO],
                                     run, [c for c in quality["cases"] if c.get("profile") == variant],
                                     variant, planned))
                continue
            if profile not in {ZERO, "few-shot-v1", FEW}:
                continue
            identity = model["sha256"]
            if run["settings"].get("mode") == "hybrid" and run["settings"].get("gpu_layers") == "auto":
                identity = [identity, model.get("requested_gpu_layers")]
            group = buckets.setdefault(matching_key(run, quality, identity), {})
            if profile not in group or run.get("started_utc", "") > group[profile][0].get("started_utc", ""):
                group[profile] = (run, model, quality)
    for group in buckets.values():
        if ZERO not in group:
            continue
        run, model, zero = group[ZERO]
        for variant in ("few-shot-v1", FEW):
            if variant in group:
                few_run, _, few = group[variant]
                pairs.append(compare(run, model, zero["cases"], few_run, few["cases"], variant))
    return pairs
