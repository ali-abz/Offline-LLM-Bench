"""Conservative diagnostics on saved answers, separate from the strict score."""
import json
import re

from . import persian, persian_generation
from .quality import FEW, GENERATION_SUITES, LEGACY_VERSION, examples_for, fixtures, reference, score
from .workloads import DOCUMENTS, LONG, QUERIES, SHORT

FENCES = re.compile(r"```(?:json)?[ \t]*\n(.*?)```", re.I | re.S)
PERFORMANCE_INPUTS = {"generation-short": [SHORT], "generation-long": [LONG],
                      "embedding-single": DOCUMENTS[:1], "embedding-batch": DOCUMENTS}


def diagnostic(case, category, expected, suite):
    if case.get("passed") or not case.get("executed"):
        return None
    output = case.get("output", "").strip()
    if not output:
        return None
    case_id = case["id"]
    at_limit = case.get("stop_reason") == "limit"
    if case.get("code_content_passed"):
        return {"kind": "Correct code with extra prose",
                "note": "The captured code passes its checks, but the reply includes additional text."}
    if at_limit and category != "instructions" and score(category, expected, output, suite)["passed"]:
        return {"kind": "Correct at limit", "note": "The captured answer passes the content checker. The recorded strict score disqualified a token-limit stop."}
    if case.get("valid_code_blocks"):
        return {"kind": "Correct code in multiple blocks",
                "note": "A code block passes the checker. The full response contains multiple blocks, while the task asks for one answer."}
    if category.startswith("programming-") and not at_limit:
        labeled = re.match(r"^(?:پاسخ|answer)[ \t]*:\s*(.+)$", output, re.S | re.I)
        if labeled and score(category, expected, labeled[1], suite)["passed"]:
            return {"kind": "Correct labeled code",
                    "note": "The code after the answer label is correct. The prompt requires the code or Python value by itself."}
    if case_id == 1 and suite == LEGACY_VERSION and category == "instructions":
        if re.search(expected[0], output) and re.search(r"\bwater\b", output, re.I):
            return {"kind": "Grader limitation", "note": "The requested word Water is present. The v1 checker required lowercase even though the prompt did not."}
    if category == "extraction":
        candidates = FENCES.findall(output)
        if candidates and all(score(category, expected, text, suite)["passed"] for text in candidates):
            return {"kind": "Correct JSON content",
                    "note": "The JSON block contains the correct fields and values. The format check reads the whole response, which includes Markdown fences."
                    + (" The response also reached its token limit." if at_limit else "")}
        if case_id == 16 and suite == LEGACY_VERSION:
            for candidate in [output, *candidates]:
                try:
                    value = json.loads(candidate)
                except (ValueError, RecursionError):
                    continue
                if isinstance(value, dict) and value == {"accepted": "Form AX", "rejected": "Form BY", "count": 2}:
                    return {"kind": "Prompt ambiguity", "note": "Form AX and Form BY identify the correct forms. The v1 prompt did not specify bare IDs."}
    if category in {"grounded", "reasoning"} and not at_limit:
        cleaned = output.rstrip(".")
        if cleaned != output and score(category, expected, cleaned, suite)["passed"]:
            return {"kind": "Correct answer with punctuation", "note": "The answer matches an accepted value after removing the final period."}
        labeled = re.findall(r"(?im)^[ \t]*(?:(?:final[ \t]+)?answer|پاسخ)\s*:[ \t]*(?:\r?\n[ \t]*)?([^\r\n]+)", output)
        if labeled and len({answer.strip().casefold() for answer in labeled}) == 1:
            if score(category, expected, labeled[0].strip(), suite)["passed"]:
                return {"kind": "Correct labeled answer", "note": "The line labeled Answer is correct. The strict grader checks the entire response."}
        if (case_id, cleaned.casefold()) in {(27, "24 cups"), (30, "mo is the shortest")}:
            return {"kind": "Correct answer with extra words", "note": "The content is correct. The strict grader expects the short answer by itself."}
    if category == "programming-repair" and not at_limit:
        if case_id == 45 and re.search(r"range\(1,\s*n\s*\+\s*1\)", output):
            return {"kind": "Correct operation shown", "note": "The answer shows the inclusive range, but returns a loop or explanation where the prompt requires one Python expression."}
        if case_id == 46 and re.search(r"return\s+sorted\(xs\)", output):
            return {"kind": "Correct operation shown", "note": "The function uses sorted(xs), which preserves the input. The prompt requires the expression alone."}
    return None


def enrich(run):
    """Attach recoverable transcripts and diagnostics without modifying the input file."""
    for model in run["models"]:
        if run.get("workload_version") == "performance-v1":
            for entry in model.get("runs", []):
                if entry.get("workload") in PERFORMANCE_INPUTS:
                    entry.setdefault("inputs", PERFORMANCE_INPUTS[entry["workload"]])
        for field in ("quality", "persian_quality", "matched_quality"):
            quality = model.get(field)
            if not quality:
                continue
            if quality.get("suite") == "retrieval-v1" and "queries" not in quality and len(quality.get("ranks", [])) == len(QUERIES):
                quality["documents"] = DOCUMENTS
                quality["queries_reconstructed"] = True
                quality["queries"] = [
                    {"prompt": prompt, "expected": DOCUMENTS[expected], "rank": rank}
                    for (prompt, expected), rank in zip(QUERIES, quality["ranks"], strict=True)
                ]
            suite = quality.get("suite")
            if suite not in GENERATION_SUITES or not isinstance(quality.get("cases"), list):
                continue
            cases = dict(enumerate(fixtures(suite), 1))
            for case in quality["cases"]:
                if case.get("id") not in cases:
                    continue
                category, prompt, expected = cases[case["id"]]
                if category != case.get("category"):
                    continue
                case.setdefault("prompt", prompt)
                case.setdefault("reference", reference(category, expected))
                finding = diagnostic(case, category, expected, suite)
                if finding:
                    case["review"] = finding
                if case.get("executed"):
                    add_quality_checks(case, category, expected, suite)
                profile = case.get("profile", quality.get("prompt_profile"))
                if profile in {"few-shot-v1", FEW} and case.get("executed") and not case.get("passed"):
                    actual = case.get("output", "").strip()
                    for index, (_, answer) in enumerate(examples_for(category, expected, suite), 1):
                        if actual.casefold() == answer.strip().casefold():
                            case["example_echo"] = f"The failed response matches the answer from worked example {index}."
                            break
    return run


def add_quality_checks(case, category, expected, suite):
    output = case.get("output")
    if output is None:
        return
    finding = case.get("review", {}).get("kind", "")
    if category == "extraction":
        bare = score(category, expected, output, suite)
        case["format_passed"] = bare["bare_object"]
        # Only credit a single unambiguous object. Never cherry-pick among alternatives.
        content = bare
        if not bare["json"] and output.count("{") == output.count("}") == 1:
            candidate = output[output.index("{"):output.index("}") + 1]
            content = score(category, expected, candidate, suite)
        case["content_passed"] = content["passed"]
        case["content_fields_passed"] = content["fields_passed"]
    elif category in {"grounded", "reasoning", *persian_generation.EXAMPLES}:
        if suite in persian.GENERATION_SUITES and case["id"] == 8:
            if persian.normalize(output.strip()).rstrip(".") == "قفسه غربی":
                case["content_passed"] = True
                return
        case["content_passed"] = score(category, expected, output, suite)["passed"] or finding in {
            "Correct answer with punctuation", "Correct labeled answer", "Correct answer with extra words",
        }
    elif category.startswith("programming-"):
        case["content_passed"] = bool(case.get("passed") or case.get("valid_code_blocks")
                                      or case.get("code_content_passed") or finding in {"Correct at limit", "Correct labeled code"})
