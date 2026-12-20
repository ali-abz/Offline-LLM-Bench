import unittest
from contextlib import redirect_stdout
from io import StringIO

from llmbench.codejudge import grade
from llmbench.quality import PROGRAM, QUICK_CASES, extraction_answer, fixtures, run_quality, score, score_answer


class CodingGraderTests(unittest.TestCase):
    def test_quality_suite_counts(self):
        cases = list(fixtures())
        self.assertEqual(len(cases), 48)
        self.assertEqual(sum(category.startswith("programming-") for category, _, _ in cases), 16)

    def test_binary_search_on_hidden_cases(self):
        case = PROGRAM[1][1]
        answer = """def solve(xs, target):
    lo = 0
    hi = len(xs)
    while lo < hi:
        mid = (lo + hi) // 2
        if xs[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(xs) and xs[lo] == target:
        return lo
    return -1
"""
        self.assertTrue(grade(case, answer)["passed"])
        self.assertFalse(grade(case, "def solve(xs, target):\n return xs.index(target)")["passed"])
        self.assertFalse(grade(case, "def solve(xs, target):\n while True:\n  x = 1")["passed"])

    def test_merge_and_trace_answers(self):
        merge = """def solve(left, right):
    result = []
    i = 0
    j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    return result + left[i:] + right[j:]
"""
        self.assertTrue(grade(PROGRAM[2][1], merge)["passed"])
        self.assertTrue(score("programming-tracing", PROGRAM[11][1], "'ce'")["passed"])
        answer = "'abcdef'[-4:-1:2]"
        self.assertFalse(score("programming-tracing", PROGRAM[11][1], answer)["passed"])

    def test_disallowed_calls_and_input_mutation(self):
        sort_case = PROGRAM[0][1]
        self.assertFalse(grade(sort_case, "def solve(xs):\n return sorted(xs)")["passed"])
        repair_case = PROGRAM[13][1]
        self.assertFalse(grade(repair_case, "xs.sort() or xs")["passed"])
        self.assertFalse(grade(repair_case, "__import__('os').getcwd()")["passed"])

    def test_comments_are_diagnostic_only(self):
        case = PROGRAM[15][1]
        answer = '# heading\n"anonymous" if name is None else name  # inline'
        marked = grade(case, answer)
        self.assertTrue(marked["passed"])
        self.assertEqual(marked["code"]["comments"], 2)
        with_hash = grade(case, '"#text" if name is None else name')
        self.assertEqual(with_hash["code"]["comments"], 0)

    def test_integer_exponentiation_is_graded_with_a_size_limit(self):
        case = PROGRAM[5][1]
        self.assertTrue(grade(case, "[x**2 for x in xs if x % 2 == 0]")["passed"])
        self.assertEqual(grade(case, "[x**999999999 for x in xs]")["reason"], "exponent size limit exceeded")

    def test_complete_fenced_code_at_cap_and_multiple_block_diagnostics(self):
        case = PROGRAM[5][1]
        code = "[x**2 for x in xs if x % 2 == 0]"
        judge = lambda text: score_answer("programming-writing", case, text, "limit")
        fence = f"```python\n{code}\n```"
        extra = judge(fence + "\nExplanation: This")
        self.assertFalse(extra["passed"])
        self.assertTrue(extra["code_content_passed"])
        result = judge(fence)
        self.assertTrue(result["passed"])
        self.assertTrue(result["complete_code_at_limit"])
        self.assertFalse(judge(fence[:-3])["passed"])
        ambiguous = judge(fence + "\n```python\n[]\n```")
        self.assertFalse(ambiguous["passed"])
        self.assertEqual(ambiguous["valid_code_blocks"], [1])
        self.assertFalse(score_answer("reasoning", ["31"], "31", "limit")["passed"])

    def test_quality_keeps_a_checkpoint_after_each_case(self):
        class Worker:
            settings = {"tokens": 128, "code_tokens": 256}

            def __init__(self):
                self.budgets = []

            def complete(self, prompt, tokens, chat):
                self.budgets.append(tokens)
                return {"output": "test", "stop_reason": "eos"}

        seen = []
        worker = Worker()
        with redirect_stdout(StringIO()):
            result = run_quality(
                worker, {"chat_template": True},
                lambda quality: seen.append(("finished", len(quality["cases"]))),
                lambda **case: seen.append(("started", case["index"])),
            )
        self.assertEqual(seen, [(phase, index) for index in range(1, 49) for phase in ("started", "finished")])
        self.assertEqual(worker.budgets, [None] * 32 + [256] * 16)
        self.assertEqual(result["executed"], 48)

    def test_extraction_preserves_value_types(self):
        self.assertTrue(extraction_answer('{"count": 1}', {"count": 1})["passed"])
        self.assertFalse(extraction_answer('{"count": true}', {"count": 1})["schema"])
        self.assertFalse(extraction_answer('{"count": 1, "count": 1}', {"count": 1})["json"])

    def test_quick_suite_preserves_full_suite_ids_and_both_profiles(self):
        class Worker:
            settings = {"tokens": 128, "code_tokens": 256, "quality_scope": "quick", "quality_profile": "paired"}

            def complete(self, prompt, tokens, chat):
                return {"output": "test", "stop_reason": "eos"}

        quality = run_quality(Worker(), {"chat_template": True}, lambda _: None)
        self.assertEqual(quality["total"], 32)
        self.assertEqual(quality["programming_questions"], 6)
        self.assertEqual([case["id"] for case in quality["cases"][::2]], list(QUICK_CASES))
        self.assertEqual({case["category"] for case in quality["cases"]},
                         {category for category, _, _ in fixtures()})


if __name__ == "__main__":
    unittest.main()
