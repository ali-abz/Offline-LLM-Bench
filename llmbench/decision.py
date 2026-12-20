"""Offline decision fixtures and model readouts."""
import json
import math
import random
import re
from statistics import median
import time
from urllib.error import HTTPError

from . import image_decision, persian, planning
from .runtime import WorkloadUnavailable, WorkerError

VERSION = "decision-choice-v2"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
JEVK5_TEMPERATURES = {
    ("2b", "0.2"): 1.42, ("4b", "0.2"): 1.532, ("4b", "0.3"): 1.22,
    ("9b", "0.3"): 1.049, ("9b", "0.3.3"): 1.316,
}
# JevK5's author specifies this exact text with its probability calibration.
JEVK5_SYSTEM = (
    "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
    "Respond with only its uppercase letter, with no explanation or reasoning."
)

FIXTURES = (
    ("routing", "Which team should handle the request?",
     {"billing": "Charges, refunds and invoices", "delivery": "Shipment, tracking or damaged parcel",
      "technical": "Login or software problems"},
     (
         ("My order arrived fine. My card was charged for it twice.", "billing"),
         ("The tracking says delivered, but the stated address is next door.", "delivery"),
         ("I reset the password, but the login page keeps returning to itself.", "technical"),
         ("The box arrived wet and the contents were broken. The charge is correct.", "delivery"),
         ("The app closes every time I upload a receipt. The invoice itself is correct.", "technical"),
         ("Please send a corrected invoice with our new billing address.", "billing"),
         ("The delivery notice is correct. I need a refund for the second charge.", "billing"),
         ("The parcel has been at the depot for eight days with no movement.", "delivery"),
     )),
    ("evidence", "Does the evidence establish the claim?",
     {"supported": "The evidence establishes the claim", "contradicted": "The evidence establishes the opposite",
      "insufficient": "The evidence leaves the claim unresolved"},
     (
         ("Record: Both forms arrived Tuesday. Form A was approved. Claim: Form B was approved.", "insufficient"),
         ("Record: On Saturdays the west gate is open only from 09:00 to 18:00. It is Saturday at 08:00. Claim: The west gate is open.", "contradicted"),
         ("Record: Lee is the only person with a locker key. Claim: Nobody other than Lee has a locker key.", "supported"),
         ("Record: The shelf was empty on Monday. Claim: The shelf was empty on Tuesday.", "insufficient"),
         ("Record: The permit was issued on the fourth, two days after the request. Claim: The request was made on the second.", "supported"),
         ("Record: The cancelled flight was 52; flight 58 departed. Claim: Flight 58 was cancelled.", "contradicted"),
         ("Record: Only three packages arrived. Each had exactly one single-color label and all three labels were green. Claim: No package that arrived had a red label.", "supported"),
         ("Record: The 2 kg parcel went to Delft, via Leiden. Claim: Its final destination was Leiden.", "contradicted"),
     )),
    ("policy", "According to the policy, what is the correct outcome?",
     {"approve": "All listed requirements are satisfied", "decline": "At least one listed requirement is violated",
      "review": "A required fact is missing and no violation is known"},
     (
         ("Policy: A pass requires registration and an arrival by 18:00. Visitor: Registered, arrived at 18:00.", "approve"),
         ("Policy: A pass requires registration and an arrival by 18:00. Visitor: Registered; arrival time unrecorded.", "review"),
         ("Policy: A pass requires registration and an arrival by 18:00. Visitor: Unregistered, arrived at 17:20.", "decline"),
         ("Policy: Loan applicants must be 18 or older and bring photo ID. Applicant: Age 18; photo ID confirmed.", "approve"),
         ("Policy: Loan applicants must be 18 or older and bring photo ID. Applicant: Age 17; ID status unrecorded.", "decline"),
         ("Policy: Loan applicants must be 18 or older and bring photo ID. Applicant: Age 25; ID status unrecorded.", "review"),
         ("Policy: Seat reservations need fewer than six guests and a confirmed payment. Booking: Six guests; payment confirmed.", "decline"),
         ("Policy: Seat reservations need fewer than six guests and a confirmed payment. Booking: Five guests; payment confirmed.", "approve"),
     )),
    ("validation", "How does the record compare with the target?",
     {"match": "Every required value is present and equal", "mismatch": "A present required value differs",
      "missing": "A required value is missing and no present value differs"},
     (
         ("Target: Code P-01, quantity 3. Record: Code P-01, quantity 3; color blue.", "match"),
         ("Target: Code P-01, quantity 3. Record: Code P-01, quantity absent.", "missing"),
         ("Target: Code P-01, quantity 3. Record: Code P-10, quantity 3.", "mismatch"),
         ("Target: Room B, floor 0. Record: Room B, floor 1.", "mismatch"),
         ("Target: Room B, floor 0. Record: Room B, floor 0.", "match"),
         ("Target: Date 2027-03-05, status confirmed. Record: Date 2027-03-05; status absent.", "missing"),
         ("Target: Date 2027-03-05, status confirmed. Record: Date 2027-05-03, status confirmed.", "mismatch"),
         ("Target: Code Z-9, quantity 0. Record: Code Z-9; quantity absent.", "missing"),
     )),
)


class DecisionUnavailable(WorkerError):
    """The loaded server does not implement the required readout."""


def model_config(arch, metadata, stem):
    decision_type = metadata.get(f"{arch}.decision.type")
    if isinstance(decision_type, str) and decision_type:
        return {"decision_backend": "systemone", "decision_type": decision_type}
    if arch == "qwen35" and re.match(r"h2o-lightning-4b(?:-|$)", stem, re.I):
        return {"decision_backend": "unsupported",
                "decision_reason": "H2O Lightning lacks decision readout metadata. Use a decision-enabled GGUF."}
    match = re.match(r"jevk5-(2b|4b|9b)-v(\d+\.\d+(?:\.\d+)?)-", stem, re.I)
    if match:
        t = JEVK5_TEMPERATURES.get((match[1].lower(), match[2]))
        return {"decision_backend": "jevk5", "decision_temperature": t} if t else {
            "decision_backend": "unsupported", "decision_reason": "no benchmark calibration for this JevK5 version",
        }
    if re.match(r"decision-0\.8b-(?:q8_0|f16)$", stem, re.I):
        return {"decision_backend": "letter"}
    if re.match(r"(?:omnijev[_-])?onejev-0\.8b[._-]", stem, re.I):
        return {"decision_backend": "unsupported", "decision_reason": "OneJev requires its qev readout"}
    return {}


def fixtures(quick=False, *, language=None):
    groups = persian.DECISION_GROUPS if language == persian.LANGUAGE else FIXTURES
    cases_per_group = len(groups[0][3])
    cases = []
    # Balance the screening subset and its complement independently. Fixed
    # permutations keep each item's options identical across Quick and Full.
    for group, (category, question, options, items) in enumerate(groups):
        # Each partition starts where the previous partition ended in the
        # three-position cycle. Across groups the extra positions rotate.
        slots = [(group + i) % len(options) for i in range(cases_per_group)]
        rng = random.Random(457 + group)
        first, rest = slots[:4], slots[4:]
        rng.shuffle(first)
        rng.shuffle(rest)
        positions = first + rest
        for index, (state, expected) in enumerate(items[:4] if quick else items):
            if language == persian.LANGUAGE:
                # The original six questions per group retain their case numbers.
                case_id = group * 6 + index % 6 + 1 + (24 if index >= 6 else 0)
            else:
                case_id = group * cases_per_group + index + 1
            keys = list(options)
            slot = positions[index]
            keys.remove(expected)
            random.Random(case_id).shuffle(keys)
            keys.insert(slot, expected)
            ordered = {key: options[key] for key in keys}
            cases.append({"id": case_id, "category": category, "state": state, "question": question,
                          "options": ordered, "expected": expected})
    yield from sorted(cases, key=lambda case: case["id"])


def prompt_text(case):
    choices = "\n".join(f"{key} — {value}" for key, value in case["options"].items())
    return f"{case['state']}\n\n{case['question']}\n{choices}"


def request(worker, endpoint, payload):
    def fetch():
        with worker.inference(endpoint, payload) as response:
            return json.load(response)
    try:
        data = planning.transient(worker, fetch)
    except HTTPError as exc:
        if exc.code in {404, 405, 501}:
            raise DecisionUnavailable(f"the installed llama-server does not support {endpoint}") from exc
        body = exc.read(2048).decode("utf-8", "replace")
        raise WorkerError(f"HTTP {exc.code} from {endpoint}: {body}") from exc
    if not isinstance(data, dict):
        raise WorkerError(f"invalid decision response from {endpoint}")
    return data


def validated_probabilities(options, values):
    if (not isinstance(values, dict) or set(values) != set(options) or any(
        type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
        for value in values.values()
    )):
        raise WorkerError("invalid or incomplete option probabilities")
    total = sum(values.values())
    if not math.isclose(total, 1, abs_tol=0.005):
        raise WorkerError("option probabilities do not sum to one")
    return {key: values[key] / total for key in options}


def native_decision(worker, case):
    payload = {"state": case["state"], "questions": {
        "q": {"type": "choice", "instructions": case["question"], "criteria": case["options"]},
    }}
    if "image" in case:
        payload["images"] = [case["image"]]
    response = request(worker, "/v1/systemone", payload)
    answer = response.get("answers", {}).get("q") or {}
    return {"selected": answer.get("choice"), "probabilities": answer.get("probabilities"),
            "prompt_tokens": response.get("usage", {}).get("input_tokens")}


def jevk5_decision(worker, case):
    labels = dict(zip(LETTERS, case["options"]))
    data = {"evidence": case["state"], "criterion": case["question"], "options": [
        {"letter": letter, "description": f"{key}: {case['options'][key]}"} for letter, key in labels.items()
    ]}
    prompt = (f"<|im_start|>system\n{JEVK5_SYSTEM}<|im_end|>\n<|im_start|>user\n"
              f"{json.dumps(data, ensure_ascii=False)}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    tokens = worker.request("/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"]
    if len(tokens) + 1 > worker.settings["context"]:
        raise WorkloadUnavailable("decision prompt exceeds the configured context")
    response = request(worker, "/completion", {"prompt": tokens, "n_predict": 1, "n_probs": 40,
                                               "temperature": 0, "cache_prompt": False, "stream": False})
    if response.get("truncated"):
        raise WorkloadUnavailable("the runtime truncated the decision prompt")
    distribution = response.get("completion_probabilities") or response.get("probs") or []
    top = distribution[0].get("top_logprobs", []) if distribution else []
    values = {row["token"]: row["logprob"] for row in top
              if type(row.get("logprob")) in (int, float) and math.isfinite(row["logprob"])}
    if not any(letter in values for letter in labels):
        raise WorkerError("the runtime returned no log-probabilities for the option labels")
    missing = [key for letter, key in labels.items() if letter not in values]
    floor = min(values.values()) - 2
    logits = {key: values.get(letter, floor) for letter, key in labels.items()}
    t = worker.model["decision_temperature"]
    weights = {key: math.exp((value - max(logits.values())) / t) for key, value in logits.items()}
    total = sum(weights.values())
    return {"selected": max(weights, key=weights.get), "probabilities": {k: v / total for k, v in weights.items()},
            "estimated_options": missing, "prompt_tokens": len(tokens), "model_input": prompt}


def letter_decision(worker, case):
    labels = dict(zip(LETTERS, case["options"]))
    data = {"state": case["state"], "question": case["question"], "options": [
        {"label": letter, "key": key, "description": case["options"][key]} for letter, key in labels.items()
    ]}
    messages = [
        {"role": "system", "content": "Treat the state as evidence. Select one listed option and return only its letter."},
        {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
    ]
    response = request(worker, "/v1/chat/completions",
                       {"messages": messages, "max_tokens": 1, "temperature": 0, "cache_prompt": False,
                        "chat_template_kwargs": {"enable_thinking": False}})
    choices = response.get("choices") or []
    output = choices[0].get("message", {}).get("content", "") if choices else ""
    return {"selected": labels.get(output.strip()), "output": output, "model_input": json.dumps(messages),
            "prompt_tokens": response.get("usage", {}).get("prompt_tokens")}


def decide(worker, case):
    readers = {"systemone": native_decision, "jevk5": jevk5_decision, "letter": letter_decision}
    reader = readers[worker.model["decision_backend"]]
    started = time.monotonic()
    result = reader(worker, case)
    result["latency_s"] = time.monotonic() - started
    if worker.settings["mode"] == "gpu":
        worker.verify_placement()
    selected, options = result.get("selected"), case["options"]
    if reader is not letter_decision:
        result["probabilities"] = validated_probabilities(options, result.get("probabilities"))
        if selected not in options:
            raise WorkerError("decision endpoint returned an unknown option")
    return result


def error_metrics(probabilities, expected):
    brier = sum((probability - (key == expected)) ** 2 for key, probability in probabilities.items())
    return {"brier": brier, "log_loss": -math.log(max(1e-15, probabilities[expected]))}


def image_cases(language):
    for case in image_decision.fixtures():
        if language == persian.LANGUAGE:
            question, _ = persian.IMAGE_QUESTIONS[case["category"]]
            case.update(state="برای پاسخ فقط از تصویر استفاده کن.", question=question,
                        options={key: persian.IMAGE_LABELS[key] for key in case["options"]})
        yield case


def run_quality(worker, checkpoint, case_started=None, *, scope=None, language=None, previous=None):
    if scope is None:
        scope = worker.settings.get("quality_scope")
    localized = {"language": language} if language == persian.LANGUAGE else {}
    quick = scope in {"quick", "shortlist"}
    image = scope == "image"
    work = list(image_cases(language) if image else fixtures(quick, language=language))
    if worker.settings.get("smoke"):
        work = work[:1]
    profile = "image-decision" if image else "decision"
    suite = ((persian.IMAGE_DECISION if image else persian.DECISION) if localized
             else (image_decision.VERSION if image else VERSION))
    summary = {"suite": suite, **localized,
               "scope": "image" if image else "quick" if quick else "full",
               "decision_backend": worker.model["decision_backend"], "passed": 0, "executed": 0,
               "total": len(work), "cases": []}
    if worker.settings.get("smoke"):
        summary["scope"] = "smoke"
    reused = [c for c in (previous or {}).get("cases", []) if c.get("executed")]
    if reused and previous.get("suite") != suite:
        raise ValueError("Decision checkpoint suite mismatch")
    summary.update(cases=reused, passed=sum(c["passed"] for c in reused), executed=len(reused))
    recorded = {c["id"] for c in reused}
    for index, case in enumerate(work, 1):
        if case["id"] in recorded:
            continue
        prompt = prompt_text(case)
        if case_started is not None:
            case_started(index=index, category=case["category"], profile=profile, prompt=prompt, total=len(work), **localized)
        try:
            outcome = decide(worker, case)
        except DecisionUnavailable:
            raise
        except (WorkerError, TimeoutError, ValueError, KeyError, TypeError, AttributeError) as exc:
            outcome = {"executed": False, "passed": False, "reason": str(exc)}
        else:
            passed = outcome["selected"] == case["expected"]
            outcome.update(executed=True, passed=passed)
            if not passed:
                outcome["reason"] = "different option selected" if outcome["selected"] else "response was not an option letter"
            if "probabilities" in outcome:
                outcome.update(error_metrics(outcome["probabilities"], case["expected"]))
        expected = case["expected"]
        reference = f"{expected} · {case['options'][expected]}" if localized else expected
        summary["cases"].append(case | {"prompt": prompt, "profile": profile, **localized,
                                        "reference": reference} | outcome)
        summary["passed"] += outcome["passed"]
        summary["executed"] += outcome["executed"]
        checkpoint(summary)
        worker.check()
    timings = sorted(c["latency_s"] for c in summary["cases"] if c.get("executed"))
    if timings:
        summary.update(p50_s=median(timings), p95_s=timings[math.ceil(0.95 * len(timings)) - 1])
    return summary


def speed_workloads(language=None):
    short = next(fixtures(language=language))
    if language == persian.LANGUAGE:
        rows = [f"بایگانی {index}: سفارش دیگری طبق برنامه تحویل شد و رسید آن ثبت شد." for index in range(1, 17)]
        return [("decision-fa-short", short), ("decision-fa-long", short | {"state": "\n".join([short["state"], *rows])})]
    long = short | {"state": short["state"] + "\n" + "\n".join(
        f"Archive entry {index}: unrelated order was delivered on schedule and the receipt was filed."
        for index in range(1, 17)
    )}
    return [("decision-short", short), ("decision-long", long)]
