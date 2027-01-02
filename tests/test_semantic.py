import unittest
from pathlib import Path

from benchmarks import evaluation, semantic, semantic_replay


def check(task, key, text, prompt="", finish="stop", history=()):
    case = dict(task=task, references=[key], prompt=prompt, history=history)
    return semantic.assess(case, text, finish)


class FinalValueTests(unittest.TestCase):
    def test_independent_format_and_key(self):
        good = check("math", "-7", "The final answer is −7.0.")
        self.assertEqual((good["verdict"], good["bare_format"]), ("correct", False))
        bad = check("math", "8", "-7")
        self.assertEqual((bad["verdict"], bad["bare_format"]), ("wrong", True))
        self.assertEqual(check("math", "8", "The final answer is −7.0.")["value"], good["value"])
        self.assertEqual(check("math", "0.1", "0.10000000000000001")["verdict"], "wrong")
        self.assertEqual(check("code", "7", "007")["verdict"], "wrong")

    def test_declines_ambiguous_and_negated_answers(self):
        for text in ("", "not 9", "8 or 9", "Answer: 9 or 8", "8. Answer: 9.",
                     "9?", "Answer: 9. Actually 8.", "9 hours", "9/9", "9%", "9e3",
                     "Answer: 9\nAnswer: 10", "Maybe 9", "The answer is not 9"):
            with self.subTest(text=text):
                self.assertEqual(check("math", "9", text)["verdict"], "abstain")

    def test_tag_identity_and_width(self):
        prompt = "Find the tag for ITEM-45. Return only its five digits."
        for text in ("ITEM-45 has the tag 00456.", "The tag for ITEM-45 is 00456.", "tag 00456"):
            self.assertEqual(check("context", "00456", text, prompt)["verdict"], "correct")
        for text in ("The tag for ITEM-46 is 00456.", "ITEM-45 | tag 00456", "Tag: 00456 or 50000"):
            self.assertEqual(check("context", "00456", text, prompt)["verdict"], "abstain")
        self.assertEqual(check("context", "00456", "tag 456", prompt)["verdict"], "wrong")

    def test_bind_expression_to_user_question(self):
        history = [dict(role="user", content="Python 3: print(6*7)"),
                   dict(role="assistant", content="Understood.")]
        def result(text):
            return check("code", "42", text, "What integer does this print?", history=history)
        self.assertEqual(result("The expression `6 * 7` evaluates to `42`.")["verdict"], "correct")
        self.assertEqual(result("The expression print(6*7) prints 43.")["verdict"], "wrong")
        for text in ("The expression 6+7 evaluates to 42.", "print(42)", "42; run()",
                     "The expression `6*7` evaluates to 42. No, it is 41."):
            self.assertEqual(result(text)["verdict"], "abstain")

    def test_clock(self):
        question = "When does it end in HH:MM?"
        self.assertEqual(check("reasoning", "09:05", "The meeting ends at 09:05.", question)
                         ["verdict"], "correct")
        for text in ("09:05 or 10:05", "25:05", "09:75", "9:05"):
            self.assertEqual(check("reasoning", "09:05", text, question)["verdict"], "abstain")

    def test_missing_termination_and_unsupported_cases(self):
        for finish in ("length", None, "unknown"):
            result = check("math", "2", "2", finish=finish)
            self.assertTrue(result["bare_format"])
            self.assertEqual((result["verdict"], result["value"]), ("abstain", None))
        for task, key in (("code", "abc"), ("summary", "7"), ("reasoning", "yes")):
            self.assertEqual(check(task, key, key)["reason"], "unsupported")
        case = dict(task="math", references=["3", "4"])
        self.assertEqual(semantic.assess(case, "3", "stop")["reason"], "unsupported")

    def test_summary_counts_abstentions(self):
        def row(review, prediction):
            return dict(review=review, verdict=prediction, bare_format=False, strict=False, credited=False)
        data = [row("correct", "correct"), row("wrong", "correct"),
                row("unresolved", "abstain"), row("correct", "abstain")]
        result = semantic_replay.summary(data)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["coverage"], 0.5)
        self.assertIsNone(semantic_replay.summary([data[-1]])["precision"])

    def test_perturbations_do_not_change_case(self):
        case = dict(id="check", task="reasoning", prompt="When does it end?", references=["09:59"])
        text = "The meeting ends at 09:59."
        accepted = semantic.assess(case, text, "stop")
        self.assertEqual(accepted["verdict"], "correct")
        self.assertEqual(sum(semantic_replay.stress(case, text, accepted).values()), 4)
        self.assertEqual(case["references"], ["09:59"])

    def test_controls_exclude_diagnostic_groups_and_validation(self):
        cases = evaluation.cases(Path("data/candidate_cases.json"))
        excluded = {"c123-code-03", "c123-code-08", "c123-context-01",
                    "c123-math-05", "c123-reasoning-07"}
        report = semantic_replay.controls(cases, excluded)
        self.assertEqual((report["groups"], report["prompts"], report["passed"]), (18, 36, 288))
        self.assertEqual(set(report["by_type"].values()), {36})
