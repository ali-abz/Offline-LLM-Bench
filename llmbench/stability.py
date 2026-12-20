"""Offline, question-level accuracy intervals and paired rank resampling."""
from collections import Counter, defaultdict
from math import ceil, sqrt
from random import Random

RESAMPLES = 2000
AREAS = {"extraction": "JSON", "instructions": "Instructions", "grounded": "Passage questions",
         "reasoning": "Reasoning", "language": "Language", "correction": "Writing correction",
         "colloquial": "Conversational Persian"}


def wilson(passed, n):
    """Two-sided 95% Wilson score interval for a binary outcome."""
    z = 1.959963984540054
    p = passed / n
    center = p + z*z / (2*n)
    radius = z * sqrt((p*(1-p) + z*z / (4*n)) / n)
    scale = 1 + z*z / n
    return [max(0., (center-radius)/scale), min(1., (center+radius)/scale)]


def ranks(totals):
    # Competition ranks: two tied leaders are both first, followed by third.
    counts = Counter(totals)
    positions = {}
    place = 1
    for value in sorted(counts, reverse=True):
        positions[value] = place
        place += counts[value]
    return [positions[x] for x in totals]


def summarize(entries):
    """entries contain (model index, aligned outcomes, expected count)."""
    scores = {}
    complete = []
    for index, values, planned in entries:
        n = len(values)
        passed = sum(values)
        scores[index] = dict(n=n, planned=planned, passed=passed, score=passed/n if n else None,
                             interval=wilson(passed, n) if n else None)
        if n and n == planned:
            complete.append((index, values))
    if len(complete) < 2:
        return scores
    n = len(complete[0][1])
    rng = Random(71093)
    draws = [[] for _ in complete]
    outright = [0] * len(complete)
    for _ in range(RESAMPLES):
        # Keep question difficulty paired across competitors, including ties.
        sample = rng.choices(range(n), k=n)
        totals = [sum(values[j] for j in sample) for _, values in complete]
        order = ranks(totals)
        if order.count(1) == 1:
            outright[order.index(1)] += 1
        for history, rank in zip(draws, order):
            history.append(rank)
    observed = ranks([sum(values) for _, values in complete])
    for (index, _), history, rank, wins in zip(complete, draws, observed, outright):
        history.sort()
        scores[index].update(rank=rank, competitors=len(complete), outright=wins/RESAMPLES,
                             first=history.count(1)/RESAMPLES,
                             low=history[ceil(.025*RESAMPLES)-1], high=history[ceil(.975*RESAMPLES)-1])
    return scores


def measures(q, task):
    """Yield a metric key, the ordered fixture identity and binary scores."""
    if task == "embedding":
        results = q.get("ranks", [])
        if not results or not all(type(r) is int and r > 0 for r in results):
            return
        identity = (len(results), tuple(q.get("documents", [])),
                    tuple((r.get("prompt"), r.get("expected")) for r in q.get("queries", [])))
        for k in (1, 3):
            yield ("", f"Recall@{k}"), identity, [int(r <= k) for r in results], q.get("cases", len(results))
        return
    cases = q.get("cases")
    if not isinstance(cases, list) or not cases:
        return
    profiles = defaultdict(list)
    for case in cases:
        profile = case.get("profile", q.get("prompt_profile", "zero-shot")) if task == "generation" else ""
        profiles[profile].append(case)
    for profile, items in profiles.items():
        areas = defaultdict(list)
        for case in sorted(items, key=lambda c: c["id"]):
            areas["Strict accuracy" if task == "generation" else "Accuracy"].append(case)
            category = case["category"]
            label = "Programming" if category.startswith("programming-") else AREAS.get(category, category.capitalize())
            areas[label].append(case)
        expected = q.get("questions", len(items)) if task == "generation" else q.get("total", len(items))
        for area, subset in areas.items():
            identity = tuple((c["id"], c["category"], c.get("prompt")) for c in subset)
            scores = [int(c["passed"]) for c in subset if c.get("executed") and type(c.get("passed")) is bool]
            # A stopped run can be missing whole rows. Its category coverage is unknown.
            planned = len(subset)
            if len(items) != expected:
                planned = expected if len(subset) == len(items) else None
            if len({c["id"] for c in subset}) != len(subset):
                planned = None
            yield (profile, area), identity, scores, planned


def comparisons(run):
    """Keep rankings local to a run, suite, scope, grader and exact question set."""
    if run.get("settings", {}).get("smoke"):
        return []
    groups = defaultdict(lambda: defaultdict(list))
    for index, model in enumerate(run["models"]):
        task = model["metadata"].get("task")
        if task not in {"generation", "embedding", "decision"} or model.get("status") not in {"completed", "partial"}:
            continue
        for field in ("quality", "persian_quality", "image_quality", "persian_image_quality"):
            q = model.get(field) or {}
            language = "fa" if field.startswith("persian") else "en"
            scope = q.get("scope", "full")
            for (profile, area), identity, values, planned in measures(q, task):
                key = (task, scope, profile, area)
                version = (q.get("suite", "legacy"), q.get("grader"), q.get("document_count"))
                groups[key][language, version, identity].append((index, values, planned))
    output = []
    for (task, scope, profile, area), cohorts in groups.items():
        rows = defaultdict(dict)
        versions = defaultdict(set)
        for cohort, ((language, version, _), entries) in enumerate(cohorts.items()):
            versions[language].add(" · ".join(str(s) for s in version[:2] if s))
            for index, result in summarize(entries).items():
                rows[index][language] = dict(result, cohort=cohort)
        output.append(dict(task=task, scope=scope, profile=profile, area=area,
                           versions={k: sorted(v) for k, v in versions.items()}, rows=dict(rows)))
    return output
