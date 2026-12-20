import unittest

from llmbench.stability import comparisons, ranks, summarize, wilson


def model(name, answers, *, language=False, scope="full", grader="v4"):
    def suite(values):
        return {"suite": "generation-fa" if language else "generation", "grader": grader,
                "scope": scope, "questions": len(values), "cases": [
                    {"profile": "zero-shot", "category": "extraction", "id": i,
                     "executed": v is not None, "passed": v, "prompt": str(i),
                     "retry": {"passed": True}} for i, v in enumerate(values, 1)]}
    return {"metadata": {"task": "generation", "id": name}, "status": "partial",
            "persian_quality" if language else "quality": suite(answers)}


class TestStability(unittest.TestCase):
    def test_intervals_and_competition_ranks(self):
        self.assertAlmostEqual(wilson(4, 4)[0], .51010916)
        self.assertAlmostEqual(wilson(4, 4)[1], 1)
        self.assertAlmostEqual(wilson(0, 4)[1], .48989084)
        self.assertEqual(ranks([2, 1, 2, 0]), [1, 3, 1, 4])

    def test_joint_draws_retain_identical_ties(self):
        entries = [(0, [0, 1, 0, 1], 4), (1, [0, 1, 0, 1], 4), (2, [1], 4)]
        result = summarize(entries)
        self.assertEqual(result[0], result[1])
        self.assertEqual(result[0]["first"], 1.)
        self.assertEqual(result[0]["outright"], 0.)
        self.assertEqual(result[0]["low"], result[0]["high"])
        self.assertNotIn("rank", result[2])
        self.assertEqual(result[0]["competitors"], 2)

    def test_unstable_ranks_and_deterministic_replay(self):
        entries = [(0, [1, 0], 2), (1, [0, 1], 2)]
        result = summarize(entries)
        self.assertEqual(result, summarize(entries))
        self.assertEqual((result[0]["low"], result[0]["high"]), (1, 2))
        self.assertAlmostEqual(result[0]["first"], .75, delta=.04)

    def test_languages_profiles_partial_cases_and_suite_boundaries(self):
        a = model("a", [True, False])
        a["persian_quality"] = model("a", [True], language=True)["persian_quality"]
        a["quality"]["cases"] += [dict(c, profile="few-shot-v2", passed=True) for c in a["quality"]["cases"]]
        b = model("b", [True, None])
        c = model("c", [True, True], scope="quick")
        d = model("d", [True, True], grader="other")
        e = model("e", [False, False])
        e["quality"]["cases"].reverse()
        groups = comparisons({"models": [a, b, c, d, e]})
        zero = next(g for g in groups if g["profile"] == "zero-shot" and g["scope"] == "full")
        self.assertEqual(zero["rows"][0]["en"]["competitors"], 2)
        self.assertEqual(zero["rows"][0]["en"]["score"], .5)
        self.assertEqual(zero["rows"][0]["fa"]["score"], 1)
        self.assertNotIn("rank", zero["rows"][0]["fa"])
        self.assertNotIn("rank", zero["rows"][1]["en"])
        self.assertNotIn("rank", zero["rows"][3]["en"])
        self.assertNotIn(2, zero["rows"])
        self.assertTrue(any(g["profile"] == "few-shot-v2" for g in groups))

    def test_embedding_and_image_measurements(self):
        embedding = {"metadata": {"task": "embedding"}, "status": "completed",
                     "quality": {"ranks": [1, 2, 4], "cases": 3, "suite": "retrieval-v1"}}
        image = {"metadata": {"task": "decision"}, "status": "completed",
                 "image_quality": {"scope": "image", "total": 1, "suite": "image",
                                   "cases": [{"id": 1, "category": "color", "passed": False, "executed": True}]}}
        groups = comparisons({"models": [embedding, image]})
        self.assertEqual([g["rows"][0]["en"]["passed"] for g in groups if g["task"] == "embedding"], [1, 2])
        self.assertTrue(any(g["scope"] == "image" and g["rows"][1]["en"]["score"] == 0 for g in groups))
