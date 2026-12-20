import base64
import json
from contextlib import contextmanager
from io import BytesIO
import unittest

from llmbench import decision, image_decision
from llmbench.references import attach
from llmbench.runtime import WorkerError


class FakeWorker:
    def __init__(self, backend, response):
        self.model = {"decision_backend": backend, "decision_temperature": 1.42}
        self.settings = {"context": 1024, "mode": "cpu", "quality_scope": "quick"}
        self.response = response
        self.calls = []

    @contextmanager
    def inference(self, endpoint, payload):
        self.calls.append((endpoint, payload))
        yield BytesIO(json.dumps(self.response).encode())

    def request(self, endpoint, payload):
        self.calls.append((endpoint, payload))
        return {"tokens": [10, 11]}

    def check(self):
        pass


class DecisionTests(unittest.TestCase):
    def test_inventory_prioritizes_native_decision_metadata_and_known_readouts(self):
        self.assertEqual(decision.model_config("modern-bert", {"modern-bert.decision.type": "laya"},
                                               "Julia-1-Q8_0")["decision_backend"], "systemone")
        self.assertEqual(decision.model_config("qwen35", {}, "jevk5-2b-v0.2-Q8_0")["decision_temperature"], 1.42)
        self.assertEqual(decision.model_config("qwen35", {}, "OneJev-0.8B.Q8_0")["decision_backend"], "unsupported")
        self.assertEqual(decision.model_config("qwen35", {}, "decision-0.8b-Q8_0")["decision_backend"], "letter")
        self.assertFalse(decision.model_config("modern-bert", {}, "some-embedding"))

    def test_quick_preserves_full_case_ids_and_reports_transcripts(self):
        quick, full = list(decision.fixtures(True)), list(decision.fixtures())
        self.assertEqual((len(quick), len(full)), (16, 32))
        self.assertTrue(all(case in full and case["expected"] in case["options"] for case in quick))
        worker = FakeWorker("systemone", {"answers": {"q": {"choice": "billing",
            "probabilities": {"billing": 0.8, "delivery": 0.1, "technical": 0.1}}}})
        result = decision.run_quality(worker, lambda _: None)
        first = result["cases"][0]
        self.assertTrue(first["passed"])
        self.assertAlmostEqual(first["brier"], 0.06)
        self.assertGreater(first["latency_s"], 0)
        self.assertEqual(worker.calls[0][0], "/v1/systemone")
        self.assertEqual(worker.calls[0][1]["questions"]["q"]["criteria"], first["options"])
        self.assertFalse(any("expected" in payload or "images" in payload for _, payload in worker.calls))
        run = {"run_id": "test", "models": [{"metadata": {"task": "decision", "id": "test"}, "quality": result}]}
        attach(run, "run.json")
        self.assertTrue(first["test_ref"]["id"].startswith("D-"))

    def test_image_suite_attaches_only_media_and_saves_it_with_the_grade(self):
        cases = list(image_decision.fixtures())
        self.assertEqual(len(cases), 16)
        self.assertEqual(len({case["image"] for case in cases}), 16)
        for case in cases:
            self.assertIn(case["expected"], case["options"])
            self.assertTrue(base64.b64decode(case["image"].split(",")[1]).startswith(b"\x89PNG\r\n\x1a\n"))
        worker = FakeWorker("systemone", {"answers": {"q": {"choice": "red",
            "probabilities": {"red": 0.9, "green": 0.05, "blue": 0.03, "yellow": 0.02}}}})
        worker.settings["quality_scope"] = "image"
        result = decision.run_quality(worker, lambda _: None)
        first = result["cases"][0]
        self.assertEqual(result["suite"], image_decision.VERSION)
        self.assertTrue(first["passed"])
        self.assertEqual(first["image"], worker.calls[0][1]["images"][0])
        self.assertFalse(any("expected" in payload for _, payload in worker.calls))
        self.assertNotIn("base64", first["prompt"])
        worker.settings["quality_scope"] = "both"
        text = decision.run_quality(worker, lambda _: None)
        image = decision.run_quality(worker, lambda _: None, scope="image")
        self.assertEqual((text["total"], image["total"]), (32, 16))
        run = {"run_id": "both", "models": [{"metadata": {"task": "decision", "id": "test"},
                                              "quality": text, "image_quality": image}]}
        attach(run, "run.json")
        text_ref = text["cases"][0]["test_ref"]
        image_ref = image["cases"][0]["test_ref"]
        self.assertNotEqual(text_ref["id"], image_ref["id"])
        self.assertEqual(image_ref["pointer"], "/models/0/image_quality/cases/0")

    def test_probability_validation_and_letter_mapping(self):
        with self.assertRaises(WorkerError):
            decision.validated_probabilities({"yes": "", "no": ""}, {"yes": 1})
        with self.assertRaises(WorkerError):
            decision.validated_probabilities({"yes": "", "no": ""}, {"yes": True, "no": 0})
        case = next(decision.fixtures())
        worker = FakeWorker("letter", {"choices": [{"message": {"content": "A"}}]})
        result = decision.decide(worker, case)
        self.assertEqual(result["selected"], list(case["options"])[0])
        self.assertNotIn("probabilities", result)
        message = json.loads(worker.calls[0][1]["messages"][1]["content"])
        self.assertEqual(message["options"][0]["key"], result["selected"])

    def test_jevk5_probability_readout_records_missing_options(self):
        worker = FakeWorker("jevk5", {"completion_probabilities": [{"top_logprobs": [
            {"token": "B", "logprob": -0.02}, {"token": "A", "logprob": -4},
        ]}]})
        case = next(decision.fixtures())
        result = decision.decide(worker, case)
        self.assertEqual(result["selected"], list(case["options"])[1])
        self.assertEqual(result["estimated_options"], [list(case["options"])[2]])
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1)
        self.assertEqual(worker.calls[-1][1]["prompt"], [10, 11])
