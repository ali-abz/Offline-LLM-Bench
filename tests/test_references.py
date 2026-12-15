import copy
import json
from pathlib import Path
import tempfile
import unittest

from llmbench.references import attach, inspect_test, load_run, records
from llmbench.rescore import rescore


class TestReferences(unittest.TestCase):
    def run_data(self):
        return {
            "schema": 1, "started_utc": "2026-12-15T07:00:00Z",
            "hardware": {"host": "PC"}, "settings": {"mode": "gpu"},
            "models": [
                {"metadata": {"id": "generator.gguf"}, "sha256": "abc",
                 "runs": [{"workload": "generation-long", "phase": "resident", "repeat": 2, "worker": 1}],
                 "quality": {"suite": "generation-quality-v2",
                             "cases": [{"id": 13, "category": "extraction", "executed": True, "passed": False,
                                        "output": '```json\n{"serial":"P-009","running":false,"fault":null}\n```'}]}},
                {"metadata": {"id": "embedder.gguf"}, "sha256": "def", "runs": [],
                 "quality": {"suite": "retrieval-v1", "ranks": [1, 2, 1, 3]}},
            ],
        }

    def test_ids_are_stable_across_report_locations_and_distinct_by_run(self):
        run = self.run_data()
        first = [row["test_ref"]["id"] for row in records(attach(copy.deepcopy(run), "one/run.json"))]
        moved = [row["test_ref"]["id"] for row in records(attach(copy.deepcopy(run), "../new/run.json"))]
        self.assertEqual(len(first), len(set(first)))
        self.assertEqual(first, moved)
        run["started_utc"] = "2026-12-15T08:00:00Z"
        later = {row["test_ref"]["id"] for row in records(attach(run, "two/run.json"))}
        self.assertFalse(set(first) & later)

    def test_lookup_traces_to_saved_quality_case_and_legacy_query(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "run.json"
            original = json.dumps(self.run_data())
            source.write_text(original)
            run = attach(load_run(source), "run.json")
            for row, pointer in zip(list(records(run))[1:3], ("/models/0/quality/cases/0", "/models/1/quality/ranks/0")):
                lookup = inspect_test("#" + row["test_ref"]["id"].lower(), [work])
                self.assertEqual(lookup["test_ref"]["pointer"], pointer)
                self.assertEqual(Path(lookup["test_ref"]["file"]), source.resolve())
            self.assertEqual(source.read_text(), original)

    def test_rescore_keeps_the_saved_answer_and_test_id(self):
        with tempfile.TemporaryDirectory() as work:
            source = Path(work) / "run.json"
            target = Path(work) / "rescored-run.json"
            run = self.run_data()
            case = run["models"][0]["quality"]["cases"][0]
            case.update(id=38, category="programming-writing", reason="unsupported arithmetic",
                        output="[x**2 for x in xs if x % 2 == 0]", stop_reason="eos", latency_s=0.25)
            saved = json.dumps(run)
            source.write_text(saved)
            before = list(records(attach(load_run(source), source)))[1]
            self.assertEqual(rescore(source, target)["fail_to_pass"], 1)
            after = inspect_test(before["test_ref"]["id"], [target])
            self.assertTrue(after["passed"])
            self.assertEqual(after["output"], case["output"])
            self.assertEqual(after["latency_s"], case["latency_s"])
            self.assertEqual(after["original_grade"], {"passed": False, "reason": "unsupported arithmetic"})
            with self.assertRaises(FileExistsError):
                rescore(source, target)
            self.assertEqual(source.read_text(), saved)


if __name__ == "__main__":
    unittest.main()
