"""Stable test references for saved benchmark data."""
import hashlib
import json
import os
from pathlib import Path

QUALITY_FIELDS = ("quality", "image_quality", "persian_quality", "persian_image_quality", "matched_quality", "challenge")


def run_identity(run):
    if run.get("run_id"):
        return run["run_id"]
    hardware = run.get("hardware", {})
    return [run.get("started_utc"), hardware.get("host"), hardware.get("os"),
            run.get("runtime"), run.get("settings")]


def test_hash(run, model, kind, key):
    identity = [run_identity(run), model["metadata"]["id"], model.get("sha256"), kind, key]
    text = json.dumps(identity, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return f"{kind}-{hashlib.sha256(text.encode()).hexdigest()[:16].upper()}"


def attach(run, source):
    """Annotate the in-memory report records with IDs and raw JSON pointers."""
    for model_index, model in enumerate(run["models"]):
        root = f"/models/{model_index}"
        for index, sample in enumerate(model.get("runs", [])):
            key = [sample.get("workload"), sample.get("repeat"), sample.get("phase"), sample.get("worker")]
            if sample.get("repeat") is None:
                key.append(index)
            sample["test_ref"] = make_reference(run, model, "P", key, source, f"{root}/runs/{index}")
        for field in QUALITY_FIELDS:
            suite = model.get(field) or {}
            if isinstance(suite.get("cases"), list):
                for index, case in enumerate(suite["cases"]):
                    key = [suite.get("suite"), case.get("id", index + 1), case.get("category")]
                    if suite.get("prompt_profile") == "paired":
                        key.append(case.get("profile"))
                    kind = "D" if model["metadata"].get("task") == "decision" else "Q"
                    case["test_ref"] = make_reference(run, model, kind, key, source, f"{root}/{field}/cases/{index}")
            query_field = "ranks" if suite.get("queries_reconstructed") else "queries"
            for index, query in enumerate(suite.get("queries", [])):
                key = [suite.get("suite"), index + 1]
                query["test_ref"] = make_reference(run, model, "E", key, source, f"{root}/{field}/{query_field}/{index}")
    return run


def make_reference(run, model, kind, key, source, pointer):
    return {"id": test_hash(run, model, kind, key), "file": str(source), "pointer": pointer,
            "model": model["metadata"]["id"]}


def read_run(source):
    run = json.loads(Path(source).read_text(encoding="utf-8"))
    if not isinstance(run, dict) or run.get("schema") != 1 or not isinstance(run.get("models"), list):
        raise ValueError(f"{source}: unsupported run file")
    return run


def load_run(source):
    from .audit import enrich

    return enrich(read_run(source))


def source_label(source, report):
    try:
        return Path(os.path.relpath(source.resolve(), report.resolve().parent)).as_posix()
    except ValueError:
        return source.resolve().as_posix()


def records(run):
    for model in run["models"]:
        yield from model.get("runs", [])
        for field in QUALITY_FIELDS:
            suite = model.get(field) or {}
            if isinstance(suite.get("cases"), list):
                yield from suite["cases"]
            yield from suite.get("queries", [])


def inspect_test(identifier, inputs=()):
    wanted = identifier.lstrip("#").upper()
    paths = []
    for item in inputs or ("runs", "benchmark-pilot"):
        path = Path(item)
        if path.is_dir():
            direct = path / "run.json"
            paths.extend([direct] if direct.is_file() else sorted(path.rglob("run.json")))
        elif inputs:
            paths.append(path)
    errors = []
    for path in dict.fromkeys(path.resolve() for path in paths):
        try:
            run = attach(load_run(path), path)
        except (OSError, ValueError, UnicodeError) as exc:
            errors.append(str(exc))
            continue
        for record in records(run):
            if record["test_ref"]["id"] == wanted:
                return {"run_started_utc": run.get("started_utc"),
                        "settings": run.get("settings"), **record}
    message = f"no saved test found for {identifier}"
    if errors:
        message += f" ({len(errors)} unreadable run files; first: {errors[0]})"
    raise ValueError(message)
