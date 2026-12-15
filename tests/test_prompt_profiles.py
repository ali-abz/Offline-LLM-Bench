import copy
import unittest

from llmbench.pairing import paired_comparisons
from llmbench.audit import enrich
from llmbench.quality import FEW, PAIRED, VERSION, ZERO, fixtures, run_quality, with_examples
from llmbench.references import attach
from llmbench.runtime import WorkloadUnavailable


class PromptProfileTests(unittest.TestCase):
    def test_paired_cases_interleave_and_preserve_unscored_attempts(self):
        events = []

        class Worker:
            settings = {"quality_profile": PAIRED, "tokens": 128, "code_tokens": 256}

            def complete(self, prompt, tokens=None, chat=False):
                if prompt.startswith("Worked examples") and "two picnic items" in prompt:
                    raise WorkloadUnavailable("too many prompt tokens")
                output = '{"serial":"P-009","running":false,"fault":null}'
                if prompt.startswith("Worked examples"):
                    output = f"```json\n{output}\n```"
                return {"output": output, "stop_reason": "eos", "prompt_tokens": 20}

        q = run_quality(Worker(), {"chat_template": True}, lambda _: None, lambda **event: events.append(event))
        self.assertEqual((q["questions"], q["total"], q["executed"]), (48, 96, 95))
        self.assertEqual([(event["index"], event["profile"]) for event in events],
                         [(i, profile) for i in range(1, 49) for profile in (ZERO, FEW)])
        self.assertEqual(q["cases"][1]["skip_kind"], "context")
        for zero, few in zip(q["cases"][::2], q["cases"][1::2], strict=True):
            self.assertEqual(zero["prompt"], few["task"])
            self.assertTrue(few["prompt"].endswith(zero["prompt"]))
            self.assertEqual(zero["token_limit"], few["token_limit"])
            self.assertEqual(len(few["examples"]), 2)

        model = {"sha256": "hash", "metadata": {"id": "test.gguf"}, "quality": q}
        run = {"run_id": "test", "hardware": {"host": "PC"}, "settings": {"mode": "gpu", "context": 1024},
               "models": [model]}
        attach(enrich(run), "run.json")
        pair, = paired_comparisons([run])
        self.assertEqual(pair["cases"][0]["change"], "Unscored")
        pump = pair["cases"][12]
        self.assertEqual(pump["change"], "Pass → fail")
        self.assertTrue(pump["few"]["content_passed"])
        self.assertFalse(pump["few"]["format_passed"])
        self.assertNotEqual(pump["zero"]["test_ref"]["id"], pump["few"]["test_ref"]["id"])

        model["quality"] = {**q, "suite": VERSION, "cases": q["cases"][:1]}
        partial, = paired_comparisons([run])
        self.assertEqual(len(partial["cases"]), 48)
        self.assertTrue(all(case["change"] == "Unscored" for case in partial["cases"]))

    def test_examples_precede_unchanged_tasks_without_changing_budgets(self):
        class Worker:
            settings = {"few_shot": True, "tokens": 128, "code_tokens": 256}

            def __init__(self):
                self.requests = []

            def complete(self, prompt, tokens=None, chat=False):
                self.requests.append((prompt, tokens, chat))
                return {"output": "test", "stop_reason": "eos"}

        worker = Worker()
        result = run_quality(worker, {"chat_template": True}, lambda _: None)
        self.assertEqual(result["prompt_profile"], "few-shot-v1")
        for (category, task, expected), (sent, tokens, chat), case in zip(
            fixtures(), worker.requests, result["cases"], strict=True
        ):
            self.assertEqual(case["task"], task)
            self.assertEqual(sent, with_examples(category, task, expected))
            self.assertEqual(sent.split("\nTask:\n")[1], task)
            self.assertEqual(sent.count("\nAnswer:\n"), 2)
            self.assertEqual(tokens, 256 if category.startswith("programming-") else None)
            self.assertTrue(chat)
        reasoning = [case for case in result["cases"] if case["category"] == "reasoning"]
        self.assertEqual(reasoning[0]["reference"], "31")
        self.assertNotIn(reasoning[0]["reference"], reasoning[0]["prompt"])

    def test_pairs_by_model_hash_settings_and_suite_not_free_vram(self):
        run = {
            "hardware": {"host": "PC", "cpu": "CPU", "os": "Linux"}, "runtime": "llama.cpp",
            "workload_version": "v1", "started_utc": "2026-12-15T07:00:00Z",
            "settings": {"mode": "gpu", "context": 1024, "few_shot": False,
                         "gpu": {"device": "CUDA0", "name": "GPU", "total": 4096, "available": 3000}},
            "models": [{"sha256": "same-hash", "metadata": {"id": "test.gguf"},
                        "quality": {"suite": "v2", "prompt_profile": "zero-shot",
                                    "cases": [{"id": 9, "category": "extraction", "executed": True,
                                               "passed": False, "task": "Extract fields."}]}}],
        }
        changed = copy.deepcopy(run)
        changed["settings"]["gpu"]["available"] = 2900
        changed["settings"]["few_shot"] = True
        quality = changed["models"][0]["quality"]
        quality["prompt_profile"] = "few-shot-v1"
        quality["cases"][0]["passed"] = True
        pairs = paired_comparisons([run, changed])
        self.assertEqual(pairs[0]["cases"][0]["change"], "Fail → pass")
        changed["settings"]["context"] = 512
        self.assertEqual(paired_comparisons([run, changed]), [])


if __name__ == "__main__":
    unittest.main()
