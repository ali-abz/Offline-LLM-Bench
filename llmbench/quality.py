"""Versioned, offline generation fixtures and deterministic graders."""
import ast
import json
import re
import urllib.error
from . import codejudge, persian, persian_generation, matched, planning
from .runtime import GENERATION_OPTIONS, WorkerError, WorkloadUnavailable

LEGACY_VERSION = "generation-quality-v1"
VERSION = "generation-quality-v2"
ZERO = "zero-shot"
FEW = "few-shot-v2"
PAIRED = "paired"
GRADER_VERSION = "grading-v4"
GENERATION_SUITES = {LEGACY_VERSION, VERSION, matched.VERSION, *persian.GENERATION_SUITES}
QUICK_CASES = (1, 8, 9, 13, 16, 17, 23, 25, 28, 32, 33, 34, 36, 38, 42, 46)

INSTRUCTIONS = [
    ("List two picnic items, one per line. Start each line with '- '. Include the word 'water'.",
     [r"(?m)\A- .+\n- .+\Z", r"\bwater\b"]),
    ("Start with READY on its own line. On the second line write a short greeting. End with DONE on its own line.",
     [r"\AREADY\n", r"\nDONE\Z", r"\A[^\n]*\n[^\n]+\n[^\n]*\Z"]),
    ("Give two colors separated by a comma and a space. Use lowercase letters only and no punctuation except that comma.",
     [r"\A[a-z]+, [a-z]+\Z"]),
    ("Write three numbered lines about trains. Each line starts with its number and a period. No heading.",
     [r"\A1\. .+\n2\. .+\n3\. .+\Z"]),
    ("Write a short reminder that contains the exact phrases 'bring a pen' and 'at noon'. Do not use an exclamation mark.",
     [r"bring a pen", r"at noon", r"\A[^!]*\Z"]),
    ("Return exactly four words about the sea, with single spaces and no punctuation.",
     [r"\A[A-Za-z]+(?: [A-Za-z]+){3}\Z"]),
    ("Write two lines. The first must start with 'Plan:'. The second must end with 'tomorrow.'.",
     [r"\APlan:", r"tomorrow\.\Z", r"\A[^\n]+\n[^\n]+\Z"]),
    ("Return only one uppercase word meaning agreement. It must start with Y and have three letters.",
     [r"\AYES\Z"]),
]
EXTRACTION = [
    ("Order A17 shipped with 3 units. No tracking number was assigned.", {"order_id": "A17", "units": 3, "tracking": None}),
    ("At the end of the day, room B4 held 12 chairs. Room A2 held 8.", {"room": "B4", "chairs": 12}),
    ("Mira's membership is active. Her account number is 704.", {"name": "Mira", "active": True, "account": 704}),
    ("The parcel weighs 2.5 kg. Its destination is Delft, via Leiden.", {"weight_kg": 2.5, "destination": "Delft"}),
    ("The west pump is off. Its serial is P-009. No fault code is recorded.", {"serial": "P-009", "running": False, "fault": None}),
    ("Ravi booked a workshop for 2027-03-05 and cancelled a different booking for 2027-03-03.", {"name": "Ravi", "date": "2027-03-05"}),
    ("The red shelf has zero packages. There are four green shelves nearby.", {"color": "red", "packages": 0}),
    ("Eva submitted two forms. Form AX was accepted and BY was rejected.", {"accepted": "AX", "rejected": "BY", "count": 2}),
]
GROUNDED = [
    ("The west gate opens at 06:40 and the north gate opens at 07:10.", "When does the north gate open?", ["07:10", "7:10"]),
    ("Locker J contains maps; locker K contains notebooks; locker L is empty.", "Which locker contains maps?", ["J", "locker J"]),
    ("The town replaced its copper pipes with steel pipes in July.", "Which material was used for the new pipes?", ["steel"]),
    ("A two-stop ferry visits Grove Island first and Rock Island second.", "What is the first island stop?", ["Grove Island"]),
    ("A bag holds 3 yellow and 5 black tokens.", "How many black tokens are in the bag?", ["5", "five"]),
    ("North Hall seats 34 people. West Hall has a piano and seats 24.", "Which hall has a piano?", ["West Hall"]),
    ("The repair lasted two hours, and the school reopened on Tuesday.", "How much did it cost?", ["NOT_FOUND"]),
    ("The lost umbrella is blue and was left beside the stairs.", "Who owns the umbrella?", ["NOT_FOUND"]),
]
REASONING = [
    ("How many books are left if 17 are borrowed from a stack of 48?", ["31"]),
    ("Which of 14, 3, 10, and 7 is second in ascending order?", ["7"]),
    ("A tray holds 6 cups. How many cups can 4 full trays hold?", ["24"]),
    ("What day comes three days after Friday?", ["Monday"]),
    ("A code is valid when it begins with B and ends with 7. Which is valid: B18, A27, B37?", ["B37"]),
    ("Lia is taller than Kim. Kim is taller than Mo. Who is shortest?", ["Mo"]),
    ("A crate starts with 9 apples, gains 4, and loses 6. How many apples remain?", ["7"]),
    ("A counter starts at 1. Double it, add 3, then double again. What is the result?", ["10"]),
]


def expression(prompt, tests, preserve=False):
    return {"prompt": prompt + " Return one Python expression using the provided variables.",
            "style": "expression", "tests": tests, "preserve": preserve}


def function(prompt, tests, banned=(), steps=5000, preserve=False):
    names = ", ".join(tests[0][0])
    return {"prompt": f"Write one Python function solve({names}). {prompt} "
            "Use assignments, if, for, while, and return. Common built-ins and list append/pop are allowed.",
            "style": "function", "tests": tests, "steps": steps, "banned": banned, "preserve": preserve}


SEARCH = [({"xs": values, "target": target}, values.index(target) if target in values else -1)
          for values, target in [([], 2), ([2], 2), ([2], 1), ([0, 2, 2, 2, 4], 2),
                                  (list(range(0, 4096, 2)), 4094), (list(range(0, 4096, 2)), 4001)]]
PROGRAM = [
    ("writing", function("Implement insertion sort in ascending order. Preserve xs. Do not use sorted or list.sort.",
                         [({"xs": data}, sorted(data)) for data in [[], [3], [1, 2, 3], [9, 6, 2, 1], [3, 1, 3, 1]]],
                         ("sorted", "sort"), preserve=True)),
    ("writing", function("Use binary search on ascending xs. Return the first index of target or -1.",
                         SEARCH, ("index",), 900, preserve=True)),
    ("writing", function("Merge the ascending lists left and right in linear time. Preserve duplicates. Do not sort.",
                         [({"left": a, "right": b}, sorted(a+b)) for a, b in
                          [([], []), ([1], []), ([], [-2, 1]), ([1, 2, 2], [0, 2, 5]), ([-4, 3], [-3, 4]),
                           (list(range(0, 192, 2)), list(range(1, 192, 2)))]],
                         ("sorted", "sort"), 8000)),
    ("writing", function("Return True if brackets in s are balanced and properly nested. The only possible characters are ()[]{}.",
                         [({"s": s}, expected) for s, expected in
                          [("", True), ("[({})]", True), ("(){}[]", True), ("([)]", False), ("[", False), ("]", False)]])),
    ("writing", expression("Clamp x to the inclusive interval from lo to hi.", [
        ({"x": x, "lo": 1, "hi": 5}, expected) for x, expected in [(-2, 1), (1, 1), (3, 3), (5, 5), (7, 5)]])),
    ("writing", expression("Return a list of the squares of the even integers in xs, preserving order.", [
        ({"xs": data}, expected) for data, expected in [([], []), ([-4, -1, 0, 2, 2], [16, 0, 4, 4]), ([3], [])]])),
    ("writing", expression("Count the values in xs that exceed threshold.", [
        ({"xs": data, "threshold": threshold}, expected) for data, threshold, expected in
        [([], 1, 0), ([1, 2, 2, 3], 2, 1), ([4, 4, 6], 3, 3)]])),
    ("writing", expression("Return the timeout from config, using 30 only if that key is missing.", [
        ({"config": data}, expected) for data, expected in
        [({}, 30), ({"timeout": 0}, 0), ({"timeout": None}, None), ({"timeout": 60}, 60)]])),
    ("tracing", {"prompt": "What list is printed by a = [1, 2]; b = a; b.append(3); print(a)?", "expected": [1, 2, 3]}),
    ("tracing", {"prompt": "What is list(range(7, 0, -3))?", "expected": [7, 4, 1]}),
    ("tracing", {"prompt": "What is [n % 3 for n in range(5) if n != 2]?", "expected": [0, 1, 0, 1]}),
    ("tracing", {"prompt": "What string is returned by 'abcdef'[-4:-1:2]? Use quotes.", "expected": "ce"}),
    ("repair", expression("Replace range(1, n) with an expression that iterates from 1 through n, inclusive.",
                          [({"n": n}, range(1, n+1)) for n in (0, 1, 5)])),
    ("repair", expression("Replace xs.sort() in result = xs.sort() so result contains sorted values and xs is unchanged.",
                          [({"xs": data}, sorted(data)) for data in ([], [2, 1, 2], [-3, 1])], preserve=True)),
    ("repair", expression("Repair len(xs) > 1 and xs[0] == target so one item can match and an empty list returns False.",
                          [({"xs": xs, "target": 1}, expected) for xs, expected in
                           [([], False), ([1], True), ([2], False), ([1, 2], True)]])),
    ("repair", expression('Repair name or "anonymous" so the default applies only when name is None.',
                          [({"name": name}, expected) for name, expected in
                           [(None, "anonymous"), ("", ""), ("Mira", "Mira")]])),
]


def text_answer(output, answers, normalize_punctuation=False, *, normalize=None):
    def normalized(text):
        return " ".join((normalize(text) if normalize else text).casefold().split())
    actual = normalized(output)
    if normalize_punctuation and actual.endswith("."):
        actual = actual[:-1]
    passed = actual in [normalized(answer) for answer in answers]
    return {"passed": passed, "reason": None if passed else "answer mismatch"}


def extraction_answer(output, expected, *, normalize=None):
    def unique(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key")
        return result

    def invalid_constant(value):
        raise ValueError(f"{value} is outside JSON")

    try:
        actual = json.loads(output, object_pairs_hook=unique, parse_constant=invalid_constant)
    except (ValueError, RecursionError):
        return {"passed": False, "reason": "invalid JSON", "json": False, "bare_object": False, "schema": False,
                "fields_passed": 0, "fields": len(expected)}
    obj = actual if isinstance(actual, dict) else {}
    schema = obj.keys() == expected.keys() and all(type(obj[key]) is type(item) for key, item in expected.items())
    def matches(actual, value):
        if normalize and type(actual) is str and type(value) is str:
            return normalize(actual) == normalize(value)
        return codejudge.exact(actual, value)

    fields = sum(key in obj and matches(obj[key], value) for key, value in expected.items())
    passed = schema and fields == len(expected)
    return {"passed": passed, "reason": None if passed else "JSON shape, types, or values differ",
            "json": True, "bare_object": isinstance(actual, dict), "schema": schema,
            "fields_passed": fields, "fields": len(expected)}


def fixtures(suite=VERSION):
    if suite == matched.VERSION:
        yield from matched.fixtures()
        return
    if suite in persian.GENERATION_SUITES:
        yield from persian.GENERATION_CASES
        if suite == persian.GENERATION:
            yield from persian_generation.extra_cases(PROGRAM)
        return
    for index, (prompt, patterns) in enumerate(INSTRUCTIONS):
        if suite == VERSION and index == 0:
            patterns = [patterns[0], r"(?i)\bwater\b"]
        yield "instructions", prompt, patterns
    clarifications = {
        1: "Report room B4.",
        5: "Use the name of the person who booked the workshop.",
        7: "Use AX and BY as IDs without the word Form.",
    }
    for index, (context, expected) in enumerate(EXTRACTION):
        keys = ", ".join(f"{key} ({'null' if value is None else type(value).__name__})" for key, value in expected.items())
        prompt = f"{context}\nReturn only a JSON object with these keys and types: {keys}."
        if suite == VERSION and index in clarifications:
            prompt += " " + clarifications[index]
        yield "extraction", prompt, expected
    for context, question, answers in GROUNDED:
        yield "grounded", f"{context}\n{question} Return only the short answer, or NOT_FOUND if unstated.", answers
    for question, answers in REASONING:
        yield "reasoning", f"{question} Return only the answer.", answers
    for kind, case in PROGRAM:
        prompt = case["prompt"] + (" Return only the Python value." if kind == "tracing" else "")
        yield f"programming-{kind}", prompt, case


def score(category, expected, output, suite=VERSION):
    normalize = persian.normalize if suite in persian.GENERATION_SUITES else None
    if category == "instructions":
        actual = normalize(output) if normalize else output
        if normalize:
            actual = "\n".join(line.rstrip() for line in actual.splitlines())
        tests = [bool(re.search(pattern, actual.strip())) for pattern in expected]
        return {"passed": all(tests), "reason": None if all(tests) else "instruction check failed",
                "constraints_passed": sum(tests), "constraints": len(tests)}
    if category == "extraction":
        return extraction_answer(output, expected, normalize=normalize)
    if category in {"grounded", "reasoning", *persian_generation.EXAMPLES}:
        abstention = "نامشخص" if normalize else "NOT_FOUND"
        if category == "correction":
            # These answers test the spelling itself, including U+200C.
            passed = output.strip().removesuffix(".") in expected
            return {"passed": passed, "reason": None if passed else "spelling mismatch"}
        grade = text_answer(output, expected, normalize_punctuation=suite != LEGACY_VERSION, normalize=normalize)
        if category == "grounded":
            grade.update(answerable=expected != [abstention],
                         abstained=(text_answer(output, [abstention], True, normalize=normalize)["passed"]
                                    if normalize else output.strip().upper() == abstention))
        return grade
    if category == "programming-tracing":
        try:
            code = codejudge.answer_code(output)
            if len(code) > 1024:
                raise ValueError("answer exceeds literal size limit")
            actual = ast.literal_eval(code)
            passed = codejudge.exact(actual, expected["expected"])
        except (SyntaxError, ValueError, RecursionError):
            passed = False
        return {"passed": passed, "reason": None if passed else "value mismatch"}
    return codejudge.grade(expected, output)


def score_answer(category, expected, output, stop_reason, suite=VERSION):
    outcome = score(category, expected, output, suite)
    if category.startswith("programming-") and outcome["passed"]:
        # A fenced answer is allowed, but prose outside a code block is not part of the requested answer.
        if codejudge.fenced_blocks(output) and not re.fullmatch(r"```(?:python|py)?[ \t]*\n.*?```", output.strip(), re.I | re.S):
            outcome.update(passed=False, reason="extra prose outside the code answer", code_content_passed=True)
    if category.startswith("programming-") and outcome["reason"] in {"multiple code blocks", "value mismatch"}:
        blocks = codejudge.fenced_blocks(output)
        if len(blocks) > 1:
            passing = [index for index, block in enumerate(blocks, 1)
                       if score(category, expected, block, suite)["passed"]]
            if passing:
                outcome["valid_code_blocks"] = passing
    if stop_reason == "limit":
        complete_code = (category in {"programming-writing", "programming-repair"}
                         and outcome["passed"] and output.count("```") == 2
                         and bool(codejudge.fenced_blocks(output)))
        if complete_code:
            outcome["complete_code_at_limit"] = True
        else:
            outcome.update(passed=False, reason="answer hit the output token limit")
    return outcome


FEW_SHOT_EXAMPLES = {
    "instructions": (
        ("Name two fruits, one per line, starting each line with '- '.", "- plum\n- pear"),
        ("Give three lowercase words separated by commas and spaces.", "quiet, bright, quick"),
    ),
    "extraction": (
        ("Bus R9 has 18 seats. No fare was entered. Return only JSON with bus_id, seats, and fare.",
         '{"bus_id":"R9","seats":18,"fare":null}'),
        ("Dana’s card K4 is inactive. Return only JSON with card_id and active.",
         '{"card_id":"K4","active":false}'),
    ),
    "grounded": (
        ("The south entrance opens at 13:15. When does it open? Return the short answer.", "13:15"),
        ("The clock is made of oak. Who built it? Return NOT_FOUND if unstated.", "NOT_FOUND"),
    ),
    "reasoning": (
        ("What is 4 times 7? Return only the answer.", "28"),
        ("Which comes last alphabetically: ivy, fir, oak? Return only the answer.", "oak"),
    ),
    "programming-function": (
        ("Write one Python function solve(values) returning the sum of positive integers in values.",
         "def solve(values):\n    total = 0\n    for value in values:\n        if value > 0:\n            total += value\n    return total"),
        ("Write one Python function solve(items) returning the first item, or None for an empty list.",
         "def solve(items):\n    if len(items) == 0:\n        return None\n    return items[0]"),
    ),
    "programming-expression": (
        ("Return one Python expression that doubles n.", "n * 2"),
        ("Replace values[0] with an expression that returns the last item.", "values[-1]"),
    ),
    "programming-tracing": (
        ("What is [8, 4, 2][1:]? Return only the Python value.", "[4, 2]"),
        ("What is len('plum')? Return only the Python value.", "4"),
    ),
}


def examples_for(category, expected, suite=VERSION):
    key = category
    if category in {"programming-writing", "programming-repair"}:
        key = f"programming-{expected['style']}"
    if key in persian_generation.EXAMPLES:
        return persian_generation.EXAMPLES[key]
    return (persian.EXAMPLES if suite in persian.GENERATION_SUITES else FEW_SHOT_EXAMPLES)[key]


def with_examples(category, prompt, expected, profile="few-shot-v1", *, suite=VERSION):
    examples = examples_for(category, expected, suite)
    if suite in persian.GENERATION_SUITES:
        prefix = "\n\n".join(f"نمونهٔ {index}\nدرخواست: {request}\nپاسخ:\n{answer}"
                             for index, (request, answer) in enumerate(examples, 1))
        return f"{prefix}\n\nپایان نمونه‌ها. مسئلهٔ زیر را با قالب خواسته‌شده پاسخ بده.\nمسئله:\n{prompt}"
    prefix = "\n\n".join(f"Example {index}\nRequest: {request}\nAnswer:\n{answer}"
                              for index, (request, answer) in enumerate(examples, 1))
    if profile == FEW:
        return (f"Worked examples\n\n{prefix}\n\nEnd of worked examples.\n\n"
                "Answer the task below using its requested output format. Use the facts in the task.\n\n"
                f"Task:\n{prompt}")
    return f"{prefix}\n\nNow answer this separate task. Use its requested output format.\nTask:\n{prompt}"


def reference(category, expected):
    """Describe the answer or grading criteria without changing the model prompt."""
    if category == "instructions":
        if expected == [r"\AYES\Z"]:
            return "YES"
        return "Required formatting and wording are specified in the prompt."
    if category in {"grounded", "reasoning", *persian_generation.EXAMPLES}:
        return " / ".join(expected)
    if category == "programming-tracing":
        return repr(expected["expected"])
    if category.startswith("programming-"):
        return f"Python {expected['style']} that passes {len(expected['tests'])} fixed checks."
    return json.dumps(expected, ensure_ascii=False)


def retry_capped(worker, record, category, expected, suite):
    """Retry once within the existing context. Never replace the first measurement."""
    cap = record["token_limit"]
    remaining = worker.settings["context"] - record["prompt_tokens"]
    limit = min(2 * cap, remaining)
    if limit <= cap:
        return {"executed": False, "reason": "No room for a larger answer in this context"}
    try:
        answer = worker.complete(record["prompt"], tokens=limit, chat=True)
    except (WorkerError, urllib.error.HTTPError, TimeoutError) as exc:
        worker.check()
        return {"executed": False, "token_limit": limit, "reason": str(exc)}
    grade = score_answer(category, expected, answer["output"], answer["stop_reason"], suite)
    return dict(answer, **grade, executed=True, token_limit=limit)


def run_quality(worker, model, checkpoint, case_started=None, *, previous=None, suite=VERSION):
    language = {"language": persian.LANGUAGE} if suite in persian.GENERATION_SUITES else {}
    if not model.get("chat_template"):
        return {"suite": suite, **language, "error": "model has no native chat template"}
    requested = worker.settings.get("quality_scope", "full")
    scope = "full" if requested == "full" or suite == matched.VERSION or (
        previous is not None and not worker.settings.get("resume_screen")) else "quick"
    work = [(case_id, case) for case_id, case in enumerate(fixtures(suite), 1)
            if scope == "full" or case_id in (range(1, 17) if language else QUICK_CASES)]
    if worker.settings.get("smoke"):
        scope, work = "smoke", work[:1]
    profile = worker.settings.get("quality_profile", "few-shot-v1" if worker.settings.get("few_shot") else ZERO)
    if worker.settings.get("smoke"):
        profile = ZERO
    profiles = (ZERO, FEW) if profile == PAIRED else (profile,)
    summary = {"suite": suite, **language, "grader": GRADER_VERSION, "scope": scope, "prompt_profile": profile, "cases": [],
               "passed": 0, "executed": 0, "total": len(work) * len(profiles),
               "questions": len(work), "question_ids": [case_id for case_id, _ in work],
               "programming_questions": sum(case[0].startswith("programming-") for _, case in work),
               "profiles": list(profiles), "decoding": dict(GENERATION_OPTIONS)}
    if previous is not None:
        if (previous.get("scope") not in {"quick", scope} or previous.get("suite") != suite
                or previous.get("grader") != GRADER_VERSION or previous.get("profiles") != list(profiles)):
            raise ValueError("the saved Quick results do not match this quality configuration")
        reused = [c for c in previous["cases"] if c.get("executed")]
        summary.update(cases=reused, passed=sum(c["passed"] for c in reused), executed=len(reused),
                       reused_attempts=len(reused))
    recorded = {(case["id"], case["profile"]) for case in summary["cases"]}
    for index, (case_id, (category, task, expected)) in enumerate(work, 1):
        for variant in profiles:
            if (case_id, variant) in recorded:
                continue
            prompt = task if variant == ZERO else with_examples(category, task, expected, variant, suite=suite)
            budget = {"extraction": "json_tokens", "reasoning": "reasoning_tokens"}.get(category)
            if category.startswith("programming-"):
                budget = "code_tokens"
            tokens = worker.settings.get(budget) if budget else None
            token_limit = tokens or worker.settings["tokens"]
            if case_started is not None:
                case_started(index=index, category=category, profile=variant, prompt=prompt, total=len(work),
                             attempt=len(summary["cases"]) + 1, attempts=summary["total"], token_limit=token_limit, **language)
            record = {"id": case_id, "category": category, "profile": variant, "prompt": prompt, "task": task, **language,
                      "reference": reference(category, expected), "token_limit": token_limit}
            if variant != ZERO:
                record["examples"] = [{"request": request, "answer": answer}
                                      for request, answer in examples_for(category, expected, suite)]
            try:
                answer = planning.transient(worker, lambda: worker.complete(prompt, tokens=tokens, chat=True))
            except WorkloadUnavailable as exc:
                outcome = {"executed": False, "passed": False, "skip_kind": "context", "reason": str(exc), **exc.details}
            except (WorkerError, urllib.error.HTTPError, TimeoutError) as exc:
                outcome = {"executed": False, "passed": False, "skip_kind": "request", "reason": str(exc)}
            else:
                outcome = score_answer(category, expected, answer["output"], answer["stop_reason"], suite)
                outcome.update(executed=True, **answer)
            summary["cases"].append(record | outcome)
            summary["passed"] += outcome["passed"]
            summary["executed"] += outcome["executed"]
            checkpoint(summary)
            if (worker.settings.get("retry_truncated") and outcome.get("stop_reason") == "limit"
                    and not outcome["passed"] and isinstance(outcome.get("prompt_tokens"), int)):
                saved = summary["cases"][-1]
                if case_started:
                    case_started(index=index, category=category, profile=variant, prompt=prompt, total=len(work),
                                 retry=True, **language)
                saved["retry"] = retry_capped(worker, saved, category, expected, suite)
                checkpoint(summary)
            if not outcome["executed"] and outcome.get("skip_kind") == "request":
                worker.check()
    return summary


def quality_shortlist(models, profile, top=1, bilingual=False):
    """Select the union of per-language, per-profile leaders, including cutoff ties."""
    profiles = (ZERO, FEW) if profile == PAIRED else (profile,)
    rankings, selected = [], {}
    for field, language, suite, ids in [("quality", "English", VERSION, QUICK_CASES),
                                       ("persian_quality", "Persian", persian.GENERATION, range(1, 17))]:
        if language == "Persian" and not bilingual:
            continue
        quick = [(i, category) for i, (category, _, _) in enumerate(fixtures(suite), 1) if i in ids]
        for label, prefix in (("Overall", ""), ("JSON extraction", "extraction"), ("Programming", "programming-")):
            required = {i for i, category in quick if category.startswith(prefix)}
            for variant in profiles:
                scores = {}
                for model in models:
                    quality = model.get(field) or {}
                    if model.get("status") not in {"completed", "partial"} or quality.get("scope") != "quick":
                        continue
                    answers = {c["id"]: c["passed"] for c in quality.get("cases", [])
                               if c.get("profile") == variant and c.get("executed") and c["id"] in required}
                    if set(answers) == required:
                        scores[model["metadata"]["id"]] = sum(answers.values())
                cutoff = sorted(scores.values(), reverse=True)[:top]
                leaders = [name for name, value in scores.items() if value >= cutoff[-1]]
                rankings.append(dict(category=f"{language} · {label}", profile=variant, score=min(cutoff, default=None),
                                     total=len(required), eligible=len(scores), leaders=leaders))
                for name in leaders:
                    selected.setdefault(name, "pending")
    return {"top": top, "rankings": rankings, "finalists": selected}
