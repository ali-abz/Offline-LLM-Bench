"""Regrade captured responses without starting an inference worker."""
import json
from pathlib import Path

from . import audit, compatibility
from .quality import GRADER_VERSION, GENERATION_SUITES, fixtures, score_answer
from .references import read_run

GRADE_FIELDS = {
    "passed", "reason", "checks", "code", "constraints_passed", "constraints", "json", "bare_object",
    "schema", "fields_passed", "fields", "answerable", "abstained", "valid_code_blocks", "complete_code_at_limit",
    "code_content_passed", "content_passed", "format_passed", "content_fields_passed", "review", "example_echo",
}


def rescore(source, output):
    source = Path(source)
    source = source / "run.json" if source.is_dir() else source
    run = read_run(source)
    compared = improved = regressed = 0
    for model in run["models"]:
        for field in ("quality", "persian_quality", "matched_quality"):
            quality = model.get(field) or {}
            suite = quality.get("suite")
            if suite not in GENERATION_SUITES or not isinstance(quality.get("cases"), list):
                continue
            questions = dict(enumerate(fixtures(suite), 1))
            for case in quality["cases"]:
                fixture = questions.get(case.get("id"))
                if not case.get("executed") or not isinstance(case.get("output"), str):
                    continue
                if fixture is None or fixture[0] != case.get("category"):
                    raise ValueError(f"saved case does not match {suite}: {case.get('id')} · {case.get('category')}")
                category, _, expected = fixture
                prior = case.get("original_grade", {"passed": case["passed"], "reason": case.get("reason")})
                result = score_answer(category, expected, case["output"], case.get("stop_reason"), suite)
                retry = case.get("retry")
                if retry and retry.get("executed") and isinstance(retry.get("output"), str):
                    for key in GRADE_FIELDS:
                        retry.pop(key, None)
                    retry.update(score_answer(category, expected, retry["output"], retry.get("stop_reason"), suite))
                for key in GRADE_FIELDS:
                    case.pop(key, None)
                case.update(result)
                if "reference" in case and category in {"grounded", "reasoning"}:
                    case["reference"] = " / ".join(expected)
                if prior != {"passed": case["passed"], "reason": case.get("reason")}:
                    case["original_grade"] = prior
                improved += int(not prior["passed"] and case["passed"])
                regressed += int(prior["passed"] and not case["passed"])
                compared += 1
            quality["grader"] = GRADER_VERSION
            quality["passed"] = sum(bool(case.get("passed")) for case in quality["cases"])
        if model.get("status") == "failed":
            for worker in model.get("workers", []):
                log = worker.get("log", "")
                if not isinstance(log, str) or not log.startswith("model-") or Path(log).name != log:
                    continue
                path = source.parent / log
                detail = compatibility.load_error(path) if path.is_file() and not path.is_symlink() else None
                if detail:
                    model.setdefault("original_reason", model.get("reason"))
                    model["reason"] = f"Model load failed: {detail} · {log}"
                    break
        if model.get("status") == "completed":
            compatibility.completion(model)
            if model["status"] == "partial":
                model["original_status"] = "completed"
    audit.enrich(run)
    if not compared:
        raise ValueError("the run has no captured generation answers a supported grader can rescore")
    run["rescore"] = {"rankings": rankings(run), "source": source.name, "grader": GRADER_VERSION, "answers": compared,
                      "fail_to_pass": improved, "pass_to_fail": regressed}
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False)
    with target.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    return {k: v for k, v in run["rescore"].items() if k != "rankings"}


def rankings(run):
    """Compare like-for-like suites. Incomplete rows get counts but no rank."""
    groups = {}
    for model in run["models"]:
        for language, field in (("English", "quality"), ("Persian", "persian_quality")):
            q = model.get(field, {})
            if q.get("suite") not in GENERATION_SUITES or not isinstance(q.get("cases"), list):
                continue
            cases = q["cases"]
            areas = {"All": cases, "JSON": [c for c in cases if c["category"] == "extraction"],
                     "Programming": [c for c in cases if c["category"].startswith("programming-")]}
            if q.get("prompt_profile") == "paired":
                for profile in q["profiles"]:
                    areas[profile] = [c for c in cases if c.get("profile") == profile]
            for area, subset in areas.items():
                if not subset:
                    continue
                key = (language, q["suite"], q.get("scope", "full"), area, q.get("prompt_profile"))
                done = [c for c in subset if c.get("executed")]
                old = [bool(c.get("original_grade", c)["passed"]) for c in done]
                new = [bool(c["passed"]) for c in done]
                checked = [c for c in done if "content_passed" in c]
                groups.setdefault(key, []).append({
                    "model": model["metadata"]["id"], "before": sum(old), "after": sum(new),
                    "executed": len(done), "scheduled": len(subset),
                    "gained": sum(not a and b for a, b in zip(old, new)),
                    "lost": sum(a and not b for a, b in zip(old, new)),
                    "content": sum(c["content_passed"] for c in checked), "checked": len(checked),
                    "complete": len(done) == len(subset) and len(cases) == q.get("total", len(cases)),
                })
    result = []
    for (language, suite, scope, area, profile), rows in groups.items():
        eligible = [r for r in rows if r["complete"]]
        for r in eligible:
            for field in ("before", "after"):
                r[field + "_rank"] = 1 + sum(other[field] > r[field] for other in eligible)
        rows.sort(key=lambda r: (r.get("after_rank", len(eligible) + 1), r["model"]))
        result.append(dict(language=language, suite=suite, scope=scope, area=area, profile=profile, rows=rows))
    return result
