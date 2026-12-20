from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from llmbench import audit, compatibility, decision, hardware, persian, quality, rescore


class GradingV4(unittest.TestCase):
    def test_persian_boundaries(self):
        def check(index, text):
            category, _, expected = persian.GENERATION_CASES[index - 1]
            return quality.score_answer(category, expected, text, "eos", persian.GENERATION)["passed"]

        self.assertFalse(check(1, "- آب  \n- آب"))
        self.assertFalse(check(1, "- آب‌پیما\n- کیف"))
        self.assertTrue(check(1, "- آب\n- کیف"))
        self.assertTrue(check(3, "جلسه‌ای در ساعت سه برگزار می‌شود."))
        self.assertTrue(check(3, "جلسه‌مان ساعت سه است."))
        self.assertFalse(check(3, "ساعت سه در جلسه ours است."))
        self.assertFalse(check(8, "قفسهٔ غربی"))
        self.assertTrue(check(8, "غربی"))

    def test_format_and_content(self):
        for suite in (quality.VERSION, persian.GENERATION):
            category, _, expected = persian.GENERATION_CASES[13]
            self.assertTrue(quality.score_answer(category, expected, "`sorted(xs)`", "eos", suite)["passed"])
            out = "Explanation\n```python\nsorted(xs)\n```"
            case = quality.score_answer(category, expected, out, "eos", suite)
            self.assertFalse(case["passed"])
            self.assertTrue(case["code_content_passed"])
        for text, credit in [('Answer: {"a":1}', True), ('{"a":0} {"a":1}', False)]:
            case = {"output": text}
            audit.add_quality_checks(case, "extraction", {"a": 1}, quality.VERSION)
            self.assertEqual(case["content_passed"], credit)
            self.assertFalse(case["format_passed"])

    def test_tied_rank_and_request_failure(self):
        models = []
        for name, executed, passed in (("x", True, True), ("y", True, True), ("z", False, False)):
            case = dict(category="extraction", executed=executed, passed=passed, original_grade={"passed": False})
            model = {"metadata": {"id": name}, "status": "completed",
                     "quality": {"suite": quality.VERSION, "cases": [case], "total": 1}}
            compatibility.completion(model)
            models.append(model)
        rows = rescore.rankings({"models": models})[0]["rows"]
        self.assertEqual([r.get("after_rank") for r in rows], [1, 1, None])
        self.assertEqual(models[2]["status"], "partial")
        self.assertEqual(rows[2]["executed"], 0)

    def test_affected_runtime_and_log(self):
        bad = "version: 0.3.0-dev (build 1, commit 0f3a71be1)"
        for family in ("lfm2-d1-omni", "kev", "laya", "h2o-lightning"):
            model = {"decision_type": family}
            self.assertTrue(compatibility.incompatibility(model, bad))
            self.assertIsNone(compatibility.incompatibility(model, "commit aa16847d7"))
        self.assertIsNone(compatibility.incompatibility({"architecture": "llama"}, bad))
        self.assertEqual(decision.model_config("qwen35", {}, "h2o-lightning-4b-stock-mixed-IQ3_XXS")["decision_backend"], "unsupported")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "worker.log"
            log.write_bytes(b"\xff\nerror loading model: unknown architecture\nexiting\n")
            self.assertEqual(compatibility.load_error(log), "unknown architecture")
        with patch("llmbench.hardware.shutil.which", return_value="/system/server"), \
                patch("pathlib.Path.is_file", return_value=True), patch("os.access", return_value=True), \
                patch("llmbench.hardware.version", side_effect=[bad, "commit aa16847d7"]):
            self.assertEqual(hardware.find_runtime(), "/usr/local/lib/ollama/llama-server")
            self.assertEqual(hardware.find_runtime("/system/server"), "/system/server")
