"""Regrade captured responses without starting an inference worker."""
import json
from pathlib import Path

from .quality import GRADER_VERSION, GENERATION_SUITES, fixtures, score_answer
from .references import read_run

GRADE_FIELDS = {
    "passed", "reason", "checks", "code", "constraints_passed", "constraints", "json", "bare_object",
    "schema", "fields_passed", "fields", "answerable", "abstained", "valid_code_blocks", "complete_code_at_limit",
    "code_content_passed",
}


def rescore(source, output):
    source = Path(source)
    source = source / "run.json" if source.is_dir() else source
    run = read_run(source)
    compared = improved = regressed = 0
    for model in run["models"]:
        for field in ("quality", "persian_quality"):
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
                for key in GRADE_FIELDS:
                    case.pop(key, None)
                case.update(result)
                if prior != {"passed": case["passed"], "reason": case.get("reason")}:
                    case["original_grade"] = prior
                improved += int(not prior["passed"] and case["passed"])
                regressed += int(prior["passed"] and not case["passed"])
                compared += 1
            quality["grader"] = GRADER_VERSION
            quality["passed"] = sum(bool(case.get("passed")) for case in quality["cases"])
    if not compared:
        raise ValueError("the run has no captured generation answers a supported grader can rescore")
    run["rescore"] = {"source": source.name, "grader": GRADER_VERSION, "answers": compared,
                      "fail_to_pass": improved, "pass_to_fail": regressed}
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(run, ensure_ascii=False, indent=2, allow_nan=False)
    with target.open("x", encoding="utf-8") as file:
        file.write(payload + "\n")
    return run["rescore"]
