from pathlib import Path
import tempfile
import unittest

from llmbench.audit import enrich
from llmbench.hardware import GIB, MIB, admission, hybrid_gpu_estimate, hybrid_layer_plan
from llmbench.quality import LEGACY_VERSION
from llmbench.runtime import Worker, WorkerError


class AuditAndPlacementTests(unittest.TestCase):
    def test_auto_hybrid_uses_per_model_live_vram_and_preserves_reserves(self):
        settings = {"mode": "hybrid", "context": 1024, "tokens": 128, "batch": 512,
                    "reserve_bytes": 3 * GIB, "gpu_reserve_bytes": 512 * MIB, "gpu_layers": "auto"}
        model = {"task": "generation", "context": 8192, "width": 4096,
                 "blocks": 32, "heads": 32, "kv_heads": 8, "weights_bytes": 4 * GIB}
        gpu = {"available": 3 * GIB}
        estimate, reason = admission(model, settings, 12 * GIB, gpu)
        self.assertIsNone(reason)
        layers = hybrid_layer_plan(model, settings, estimate, gpu)
        budget = gpu["available"] - settings["gpu_reserve_bytes"]
        self.assertGreater(layers, 1)
        self.assertLess(layers, model["blocks"])
        self.assertLessEqual(hybrid_gpu_estimate(model, estimate, layers), budget)
        self.assertGreater(hybrid_gpu_estimate(model, estimate, layers + 1), budget)
        smaller = {**model, "weights_bytes": GIB}
        small_estimate, reason = admission(smaller, settings, 12 * GIB, gpu)
        self.assertIsNone(reason)
        self.assertEqual(hybrid_layer_plan(smaller, settings, small_estimate, gpu), 32)
        self.assertEqual(hybrid_layer_plan(model, {**settings, "gpu_layers": 8}, estimate, gpu), 8)
        self.assertIn("no GPU layers fit", admission(model, settings, 12 * GIB, {"available": 600 * MIB})[1])
        self.assertIn("RAM reserve", admission(model, settings, 5 * GIB, gpu)[1])

    def test_audit_marks_formatting_without_modifying_strict_grade(self):
        cases = [
            {"id": 11, "category": "extraction", "executed": True, "passed": False,
             "output": '```json\n{"name":"Mira","active":true,"account":704}\n```'},
            {"id": 19, "category": "grounded", "executed": True, "passed": False, "output": "Steel."},
            {"id": 22, "category": "grounded", "executed": True, "passed": False, "output": "North Hall."},
        ]
        run = {"models": [{"quality": {"suite": LEGACY_VERSION, "cases": cases, "passed": 0}}]}
        enrich(run)
        self.assertEqual(cases[0]["review"]["kind"], "Correct JSON content")
        self.assertEqual(cases[1]["review"]["kind"], "Correct answer with punctuation")
        self.assertNotIn("review", cases[2])
        self.assertFalse(any(case["passed"] for case in cases))
        self.assertIn("Mira", cases[0]["prompt"])

    def test_gpu_only_rejects_host_weights_or_split_compute(self):
        gpu_log = (
            "offloaded 17/17 layers to GPU\n"
            "CUDA0 model buffer size = 762 MiB\n"
            "CUDA0 KV buffer size = 32 MiB\n"
            "CUDA0 compute buffer size = 65 MiB\n"
            "CUDA_Host compute buffer size = 9 MiB\n"
            "graph: nodes = 505, splits = 1, input tensors = 9\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "worker.log"
            worker = Worker("llama-server", {"task": "generation"}, {"mode": "gpu", "gpu": {"device": "CUDA0"}}, log)
            log.write_text(gpu_log)
            self.assertEqual(worker.verify_placement()["gpu_layers"], 17)
            for trail in ("CPU_Mapped model buffer size = 10 MiB", "graph: nodes = 505, splits = 2"):
                log.write_text(gpu_log + trail)
                with self.assertRaises(WorkerError):
                    worker.verify_placement()


if __name__ == "__main__":
    unittest.main()
