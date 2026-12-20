from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from llmbench import decision, image_decision, persian, quality
from llmbench.__main__ import retrieval
from llmbench.references import attach, inspect_test, records


class PersianTests(unittest.TestCase):
    def test_persian_text_normalization_preserves_strict_json_and_python(self):
        cases = list(quality.fixtures(persian.GENERATION))
        self.assertEqual(len(cases), 82)
        self.assertFalse(quality.score("instructions", cases[0][2], "- آب\n- آب", persian.GENERATION)["passed"])
        self.assertFalse(quality.score("instructions", cases[2][2], "در ساعت سه، به یاد می‌آوریم.", persian.GENERATION)["passed"])
        self.assertTrue(quality.score("instructions", cases[2][2], "جلسه ساعت سه برگزار می‌شود.", persian.GENERATION)["passed"])
        self.assertTrue(quality.score("reasoning", ["28"], "۲٨", persian.GENERATION)["passed"])
        self.assertTrue(quality.score("grounded", ["مینا"], "مِينا", persian.GENERATION)["passed"])
        self.assertFalse(quality.score("reasoning", ["28"], "پاسخ: ۲۸", persian.GENERATION)["passed"])
        self.assertFalse(quality.score("reasoning", ["28"], "۲۸")["passed"])
        category, prompt, expected = cases[3]
        output = '{"id":"A17","count":3,"tracking":null}'
        self.assertTrue(quality.score(category, expected, output, persian.GENERATION)["passed"])
        for invalid in (output.replace(":3", ":۳"), "```json\n" + output + "\n```", output.replace(":3", ':"3"')):
            self.assertFalse(quality.score(category, expected, invalid, persian.GENERATION)["passed"])
        self.assertIn("نمونهٔ", quality.with_examples(category, prompt, expected, quality.FEW, suite=persian.GENERATION))
        category, _, expected = cases[14]
        self.assertEqual(category, "programming-tracing")
        self.assertTrue(quality.score(category, expected, "[4, 8]", persian.GENERATION)["passed"])
        self.assertFalse(quality.score(category, expected, "[۴, ۸]", persian.GENERATION)["passed"])

    def test_persian_code_grades_real_value_error_and_flags_extra_prose(self):
        category, _, expected = persian.GENERATION_CASES[12]
        code = "def solve(xs, target):\n    try:\n        return xs.index(target)\n    except ValueError:\n        return -1"
        fenced = f"```python\n{code}\n```"
        self.assertTrue(quality.score_answer(category, expected, fenced, "eos", persian.GENERATION)["passed"])
        extra = quality.score_answer(category, expected, "پاسخ:\n" + fenced, "eos", persian.GENERATION)
        self.assertFalse(extra["passed"])
        self.assertTrue(extra["code_content_passed"])
        unsupported = code.replace("xs.index(target)", "eval(target)")
        self.assertFalse(quality.score(category, expected, unsupported, persian.GENERATION)["passed"])

    def test_persian_retrieval_uses_positive_documents_and_saves_references(self):
        count = len(persian.DOCUMENTS)
        expected = [target for _, target in persian.QUERIES]

        class Worker:
            def embed(self, texts, keep_vectors=False):
                self.inputs = getattr(self, "inputs", [])
                start = len(self.inputs)
                self.inputs.extend(texts)
                assert len(texts) <= 16
                self.keep_vectors = keep_vectors
                return {"vectors": [
                    [float(index == target) for index in range(count)]
                    for target in [*range(count), *expected][start:start+len(texts)]
                ]}

        worker = Worker()
        result = retrieval(worker, persian.LANGUAGE)
        self.assertTrue(worker.keep_vectors)
        self.assertEqual(worker.inputs, [*persian.DOCUMENTS, *(prompt for prompt, _ in persian.QUERIES)])
        self.assertEqual((result["cases"], result["recall_at_1"], result["recall_at_3"], result["mrr"]), (56, 1, 1, 1))
        self.assertEqual((count, result["ndcg_at_5"], result["recall_at_5"]), (208, 1, 1))
        self.assertEqual(len(set(persian.DOCUMENTS)), count)
        self.assertEqual(len(set(expected)), 56)
        run = {"schema": 1, "run_id": "test-fa", "models": [
            {"metadata": {"task": "embedding", "id": "test.gguf"}, "persian_quality": result}
        ]}
        with TemporaryDirectory() as directory:
            source = Path(directory) / "run.json"
            source.write_text(json.dumps(run), encoding="utf-8")
            refs = list(records(attach(run, source)))
            self.assertEqual(len(refs), 56)
            record = inspect_test(refs[0]["test_ref"]["id"], [source])
            self.assertEqual(record["test_ref"]["pointer"], "/models/0/persian_quality/queries/0")

    def test_persian_decisions_have_complete_choices_and_shared_images(self):
        text = list(decision.fixtures(language=persian.LANGUAGE))
        self.assertEqual(len(text), 48)
        self.assertEqual(len({case["id"] for case in text}), 48)
        self.assertTrue(all(case["expected"] in case["options"] for case in text))
        images = list(decision.image_cases(persian.LANGUAGE))
        self.assertEqual(len(images), 16)
        for localized, english in zip(images, image_decision.fixtures(), strict=True):
            self.assertEqual(localized["image"], english["image"])
            self.assertEqual(localized["expected"], english["expected"])
            self.assertEqual(list(localized["options"]), list(english["options"]))
            self.assertNotEqual(localized["question"], english["question"])

    def test_persian_image_endpoint_receives_localized_descriptions(self):
        cases = list(decision.image_cases(persian.LANGUAGE))

        class Worker:
            settings = {"mode": "cpu"}
            model = {"decision_backend": "systemone"}
            count = 0

            def check(self):
                pass

            @contextmanager
            def inference(self, endpoint, payload):
                case = cases[self.count]
                self.count += 1
                assert endpoint == "/v1/systemone"
                assert payload["images"] == [case["image"]]
                assert payload["questions"]["q"]["instructions"] == case["question"]
                assert payload["questions"]["q"]["criteria"] == case["options"]
                choice = case["expected"]
                response = {"answers": {"q": {"choice": choice,
                            "probabilities": {key: int(key == choice) for key in case["options"]}}}}
                yield BytesIO(json.dumps(response).encode())

        worker = Worker()
        result = decision.run_quality(worker, lambda _: None, scope="image", language=persian.LANGUAGE)
        self.assertEqual((worker.count, result["passed"], result["suite"]), (16, 16, persian.IMAGE_DECISION))
        self.assertIn("قرمز", result["cases"][0]["reference"])
