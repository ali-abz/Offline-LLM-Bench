"""Offline build checks and bounded, local worker diagnostics."""
import re
import subprocess
from pathlib import Path


def version(binary):
    if not binary:
        return ""
    try:
        return subprocess.check_output([binary, "--version"], stderr=subprocess.STDOUT,
                                       text=True, errors="replace", timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def affected_build(build):
    return bool(re.search(r"\bcommit 0f3a71be1\b", build or ""))


def incompatibility(model, build):
    if model.get("decision_reason"):
        return model["decision_reason"]
    # Restrict the blocklist to the observed build and affected families.
    if not affected_build(build):
        return None
    family = model.get("decision_type", "")
    if model.get("name") == "H2O Lightning 4B" and model.get("architecture") == "qwen35":
        family = "h2o-lightning"
    if model.get("architecture") == "lfm3" or family in {
        "h2o-lightning", "lfm2-d1-omni", "kev", "julia", "laya"
    }:
        return ("Incompatible runtime 0f3a71be1 for " + (family or "lfm3") +
                ". Select a compatible llama-server under Hardware or with --runtime.")
    return None


def load_error(path):
    try:
        with Path(path).open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 65536))
            lines = stream.read(65536).decode(errors="replace").splitlines()
    except OSError:
        return None
    for line in reversed(lines):
        if "error loading model: " in line:
            return line.split("error loading model: ", 1)[1][:400]
    return None


def completion(model):
    """Distinguish missing measurements from wrong answers."""
    if model.get("status") != "completed":
        return
    issues = []
    for field in ("quality", "persian_quality", "image_quality", "persian_image_quality", "matched_quality", "challenge"):
        suite = model.get(field) or {}
        if suite.get("error"):
            issues.append(f"{field}: {suite['error']}")
        elif isinstance(suite.get("cases"), list):
            missing = suite.get("total", len(suite["cases"])) - sum(bool(c.get("executed")) for c in suite["cases"])
            if missing:
                issues.append(f"{field}: {missing} unscored")
    missing = sum(r.get("status") in {"skipped", "failed"} for r in model.get("runs", []))
    if missing:
        issues.append(f"{missing} speed attempts unavailable")
    if issues:
        model.update(status="partial", reason=" · ".join(issues))
