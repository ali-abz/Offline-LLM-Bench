import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llmbench.__main__ import bench
from llmbench.hardware import GIB
from llmbench.quality import fixtures, with_examples, FEW


class BenchmarkEventTests(unittest.TestCase):
    def arguments(self, directory, cancel_file=None):
        return argparse.Namespace(
            mode="cpu", context=1024, tokens=128, batch=512, threads=1, consecutive=2, independent=2,
            reserve_gib=3, timeout=180, quality=False, speed=None, code_tokens=256, quality_profile="paired", quality_scope="full",
            gpu_layers=8, gpu_reserve_mib=512, cancel_file=cancel_file,
            events=True, runtime=None, directory=directory, model=[], model_id=["demo[1].gguf"],
            out=str(Path(directory) / "run"),
        )

    def test_exact_model_id_and_structured_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            models = [
                {"id": "demo[1].gguf", "error": "invalid header"},
                {"id": "demo1.gguf", "error": "invalid header"},
            ]
            captured = io.StringIO()
            with (patch("llmbench.__main__.scan", return_value=models),
                  patch("llmbench.__main__.hardware.find_runtime", return_value="llama-server"),
                  patch("llmbench.__main__.subprocess.check_output", return_value="test runtime"),
                  patch("llmbench.__main__.hardware.inventory", return_value={}),
                  patch("llmbench.__main__.hardware.memory", return_value={"available": 8 * 1024**3}),
                  redirect_stdout(captured)):
                self.assertEqual(bench(self.arguments(directory)), 0)
            events = [json.loads(line) for line in captured.getvalue().splitlines()]
            self.assertEqual(events[0], {"event": "inventory_check"})
            self.assertEqual(events[1], {"event": "run_started", "models": 1})
            self.assertEqual(events[2]["model"], "demo[1].gguf")
            self.assertEqual(events[-2]["status"], "skipped")
            saved = json.loads((Path(directory) / "run" / "run.json").read_text())
            self.assertEqual(len(saved["models"]), 1)
            self.assertTrue(saved["settings"]["speed"])

    def test_preexisting_stop_request_does_not_start_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            cancel_file = Path(directory) / "stop"
            cancel_file.touch()
            with (patch("llmbench.__main__.hardware.find_runtime") as runtime,
                  self.assertRaises(KeyboardInterrupt)):
                bench(self.arguments(directory, cancel_file))
            runtime.assert_not_called()

    def test_quality_only_runs_on_one_worker_without_performance_repeats(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(directory)
            args.quality = True
            args.consecutive = args.independent = 0
            model = {"id": args.model_id[0], "size_bytes": 1, "task": "generation", "chat_template": True}
            with (patch("llmbench.__main__.scan", return_value=[model]),
                  patch("llmbench.__main__.hardware.find_runtime", return_value="llama-server"),
                  patch("llmbench.__main__.subprocess.check_output", return_value="test runtime"),
                  patch("llmbench.__main__.hardware.inventory", return_value={}),
                  patch("llmbench.__main__.hardware.memory", return_value={"available": 8 * 1024**3}),
                  patch("llmbench.__main__.hardware.admission", return_value=(1, None)),
                  patch("llmbench.__main__.model_hash", return_value="test hash"),
                  patch("llmbench.__main__.Worker") as worker,
                  patch("llmbench.__main__.performance") as performance,
                  patch("llmbench.__main__.run_quality", return_value={"executed": 1}) as quality,
                  redirect_stdout(io.StringIO())):
                worker.return_value.__enter__.return_value = worker.return_value
                worker.return_value.placement = {"placement": "cpu"}
                worker.return_value.load_seconds = 0.1
                worker.return_value.samples = []
                self.assertEqual(bench(args), 0)
            worker.assert_called_once()
            quality.assert_called_once()
            performance.assert_not_called()
            saved = json.loads((Path(args.out) / "run.json").read_text())
            self.assertFalse(saved["settings"]["speed"])
            self.assertEqual(saved["models"][0]["runs"], [])
            self.assertEqual(saved["models"][0]["status"], "completed")

    def test_shortlist_runs_only_missing_cases_for_all_leaders(self):
        requests, loads = [], []
        prompts = {}
        for case_id, (category, prompt, answer) in enumerate(fixtures(), 1):
            prompts[prompt] = (case_id, False, answer)
            prompts[with_examples(category, prompt, answer, FEW)] = (case_id, True, answer)

        class FakeWorker:
            placement = {"placement": "cpu"}
            load_seconds = 0.1
            samples = []

            def __init__(self, _runtime, model, settings, log, **_):
                self.name = model["id"]
                self.settings, self.log = settings, log
                loads.append(self.name)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def check(self):
                pass

            def complete(self, prompt, **_):
                case_id, few, answer = prompts[prompt]
                requests.append((self.name, case_id, few))
                output = "test"
                if self.name == "json.gguf" and case_id == 13:
                    output = json.dumps(answer)
                if case_id == 38 and (self.name == "code.gguf" or self.name == "tie.gguf" and few):
                    output = "[x*x for x in xs if x % 2 == 0]"
                return {"output": output, "stop_reason": "eos"}

        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(directory)
            args.quality = True
            args.speed = True
            args.consecutive, args.independent = 1, 0
            args.quality_scope = "shortlist"
            args.model_id = ["json.gguf", "code.gguf", "tie.gguf", "lower.gguf"]
            models = [{"id": name, "size_bytes": 1, "task": "generation", "chat_template": True}
                      for name in args.model_id]
            captured = io.StringIO()
            with (patch("llmbench.__main__.scan", return_value=models),
                  patch("llmbench.__main__.hardware.find_runtime", return_value="llama-server"),
                  patch("llmbench.__main__.subprocess.check_output", return_value="test runtime"),
                  patch("llmbench.__main__.hardware.inventory", return_value={}),
                  patch("llmbench.__main__.hardware.memory", return_value={"available": 8 * 1024**3}),
                  patch("llmbench.__main__.hardware.admission", return_value=(1, None)),
                  patch("llmbench.__main__.model_hash", side_effect=lambda model, _: model["id"]),
                  patch("llmbench.__main__.Worker", FakeWorker),
                  patch("llmbench.__main__.performance", return_value=()) as speed,
                  redirect_stdout(captured)):
                self.assertEqual(bench(args), 0)
            self.assertEqual(loads, args.model_id + args.model_id[:3])
            self.assertEqual(speed.call_count, 4)
            self.assertEqual(len(requests), 3 * 96 + 32)
            self.assertEqual(len(requests), len(set(requests)))
            saved = json.loads((Path(args.out) / "run.json").read_text())
            finalists = saved["shortlist"]["finalists"]
            self.assertEqual(finalists, {name: "completed" for name in args.model_id[:3]})
            self.assertEqual(saved["shortlist"]["rankings"][-1]["leaders"], ["code.gguf", "tie.gguf"])
            for m in saved["models"][:3]:
                self.assertEqual(m["quality"]["reused_attempts"], 32)
                self.assertEqual(m["quality"]["scope"], "full")
                self.assertEqual(len(m["quality"]["cases"]), 96)
                self.assertEqual(len({w["log"] for w in m["workers"]}), 2)
            self.assertEqual(saved["models"][-1]["quality"]["scope"], "quick")
            events = [json.loads(line) for line in captured.getvalue().splitlines()]
            self.assertEqual(sum(event["event"] == "shortlist_selected" for event in events), 1)

    def test_auto_layer_count_is_per_model_and_reused_on_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            args = self.arguments(directory)
            args.mode, args.gpu_layers = "hybrid", "auto"
            args.consecutive, args.independent = 1, 1
            args.model_id = ["small.gguf", "large.gguf"]
            models = [{"id": name, "size_bytes": weights, "weights_bytes": weights, "task": "generation",
                       "width": 4096, "blocks": 32, "heads": 32, "kv_heads": 8, "context": 8192}
                      for name, weights in zip(args.model_id, [GIB, 4*GIB], strict=True)]
            gpu = {"available": 3 * GIB, "device": "CUDA0"}
            larger_headroom = {**gpu, "available": 4 * GIB}
            result = [("generation-short", {"status": "completed"}, ""),
                      ("generation-long", {"status": "completed"}, "")]
            with (patch("llmbench.__main__.scan", return_value=models),
                  patch("llmbench.__main__.hardware.find_runtime", return_value="llama-server"),
                  patch("llmbench.__main__.subprocess.check_output", return_value="test runtime"),
                  patch("llmbench.__main__.hardware.inventory", return_value={}),
                  patch("llmbench.__main__.hardware.cuda_device", return_value=gpu),
                  patch("llmbench.__main__.hardware.refresh_cuda", side_effect=[gpu, gpu, larger_headroom] * 2),
                  patch("llmbench.__main__.hardware.memory", return_value={"available": 12 * GIB}),
                  patch("llmbench.__main__.model_hash", side_effect=lambda model, _: model["id"]),
                  patch("llmbench.__main__.Worker") as worker,
                  patch("llmbench.__main__.performance", return_value=result),
                  redirect_stdout(io.StringIO())):
                worker.return_value.__enter__.return_value = worker.return_value
                worker.return_value.placement = {"placement": "hybrid"}
                worker.return_value.load_seconds = 0.1
                worker.return_value.samples = []
                self.assertEqual(bench(args), 0)
            counts = [call.args[2]["gpu_layers"] for call in worker.call_args_list]
            self.assertEqual(counts[:2], [32, 32])
            self.assertEqual(counts[2], counts[3])
            self.assertGreater(counts[2], 0)
            self.assertLess(counts[2], 32)
            saved = json.loads((Path(args.out) / "run.json").read_text())
            self.assertEqual(saved["settings"]["gpu_layers"], "auto")
            self.assertEqual([m["requested_gpu_layers"] for m in saved["models"]], counts[::2])


if __name__ == "__main__":
    unittest.main()
