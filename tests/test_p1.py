from collections import Counter
import json
import unittest

from llmbench import decision, persian, quality
from llmbench.runtime import Worker, WorkloadUnavailable


class PersianExpansion(unittest.TestCase):
    def test_decisions_balance_and_assumptions(self):
        for language in ("fa", None):
            full = list(decision.fixtures(language=language))
            quick = list(decision.fixtures(True, language=language))
            self.assertEqual(len(quick), 16)
            self.assertTrue(all(c in full for c in quick))
            for cases in (quick, full):
                counts = Counter(list(c["options"]).index(c["expected"]) for c in cases)
                for category in {c["category"] for c in cases}:
                    block = Counter(list(c["options"]).index(c["expected"]) for c in cases if c["category"] == category)
                    self.assertEqual(len(block), 3)
                    self.assertLessEqual(max(block.values()) - min(block.values()), 1)
                self.assertEqual(len(counts), 3)
                self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        cases = {c["id"]: c for c in decision.fixtures(language="fa")}
        self.assertIn("۰۸:۰۰ صبح", cases[8]["state"])
        self.assertIn("یک برچسب تک‌رنگ", cases[10]["state"])
        self.assertEqual(cases[10]["expected"], "supported")

    def test_legacy_and_full(self):
        v1 = list(quality.fixtures(persian.LEGACY_GENERATION))
        v2 = list(quality.fixtures(persian.GENERATION))
        self.assertEqual(len(v1), 16)
        self.assertEqual(v1, v2[:16])
        self.assertEqual(len(set(p for _, p, _ in v2)), 82)
        self.assertEqual(sum(c.startswith("programming-") for c, _, _ in v2), 16)
        for category, prompt, answer in v2:
            self.assertIn(prompt, quality.with_examples(category, prompt, answer, quality.FEW, suite=persian.GENERATION))
            if category.startswith("programming") or category == "instructions":
                continue
            text = json.dumps(answer) if category == "extraction" else answer[0]
            self.assertTrue(quality.score(category, answer, text, persian.GENERATION)["passed"], prompt)
            self.assertFalse(quality.score(category, answer, "غلط", persian.GENERATION)["passed"], prompt)
        self.assertFalse(quality.score("correction", ["می‌روم"], "میروم", persian.GENERATION)["passed"])

    def test_quick_reuse_and_optional_retry(self):
        class Fake:
            settings = dict(tokens=64, code_tokens=96, json_tokens=72, reasoning_tokens=80,
                            quality_scope="shortlist", quality_profile="paired", context=180, retry_truncated=True)
            calls = []
            def complete(self, prompt, tokens, chat):
                self.calls.append((prompt, tokens))
                if len(self.calls) == 1:
                    return dict(output="partial", stop_reason="limit", prompt_tokens=88)
                return dict(output="- آب\n- کیف", stop_reason="eos", prompt_tokens=88)

        worker = Fake()
        args = worker, {"chat_template": True}, lambda _: None
        quick = quality.run_quality(*args, suite=persian.GENERATION)
        self.assertEqual(quick["total"], 32)
        first = quick["cases"][0]
        self.assertTrue(first["retry"]["passed"])
        self.assertFalse(first["passed"])
        self.assertEqual(first["retry"]["token_limit"], 92)
        full = quality.run_quality(*args, previous=quick, suite=persian.GENERATION)
        self.assertEqual((full["total"], full["reused_attempts"], len(worker.calls)), (164, 32, 165))
        self.assertEqual(full["passed"], 1)
        self.assertEqual({c["token_limit"] for c in full["cases"] if c["category"] == "extraction"}, {72})
        self.assertEqual({c["token_limit"] for c in full["cases"] if c["category"] == "reasoning"}, {80})
        self.assertEqual(len(set(p for p, _ in worker.calls)), 164)

    def test_thinking_control_is_template_specific(self):
        for supported in (True, False):
            worker = Worker("fake", {"thinking_control": supported},
                            {"tokens": 12, "context": 13, "disable_thinking": True}, None)
            calls = []
            worker.request = lambda endpoint, data: calls.append(data) or {"prompt": "prompt"}
            worker.token_count = lambda _: 10
            with self.assertRaises(WorkloadUnavailable):
                worker.complete("test", chat=True)
            self.assertEqual(calls[0].get("chat_template_kwargs"), {"enable_thinking": False} if supported else None)
