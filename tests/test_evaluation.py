import json
from pathlib import Path
import tempfile
import unittest
from benchmarks import evaluation as e


class QualityTests(unittest.TestCase):
    def test_pilot(self):
        data = e.cases()
        self.assertEqual(len(data),30)
        self.assertEqual(sum(x["split"]=="validation" for x in data),7)
        for c in data:
            for ref in c["references"]:
                self.assertAlmostEqual(e.score(c,ref),1.)
            self.assertEqual(e.score(c,""),0)

    def test_sign_and_code(self):
        def score(task, ref, answer):
            return e.score(dict(task=task,references=[ref]),answer)
        self.assertEqual(score("math","-246","246"),0)
        self.assertEqual(score("math","-246","−246.0"),1)
        self.assertEqual(score("code","A","a"),0)
        self.assertEqual(score("code","0","print(0)"),0)
        self.assertLess(score("summary","one two","two one"),1)
        self.assertGreater(score("translation","buenos días","buenos dias"),0)

    def test_numeric_correctness_and_compliance(self):
        case = dict(task="math", references=["36"])
        for answer in ("15 percent of 240 is 36", "Final answer: +36.", "6 * 6 = 36.0"):
            result = e.assess(case, answer)
            self.assertEqual((result["strict_quality"], result["quality"]), (0,1))
            self.assertEqual(e.assess(case, answer, True)["quality"], 0)
        for bad in ("36 or 42", "Answer: -36", "36 + 2 = 38", "Not 36", "36%", "Answer: 36.5"):
            self.assertEqual(e.score(case, bad), 0)
        self.assertEqual(e.score(dict(task="math",references=["-246"]),"x = −246"), 1)

    def test_literal_output_wrappers(self):
        case = dict(task="code",references=["Ab"])
        for good in ("The output is Ab", "Output: \x60Ab\x60", "\x60\x60\x60text\nAb\n\x60\x60\x60",
                     "The output of \x60print(x)\x60 in Python is \x60Ab\x60."):
            self.assertEqual(e.assess(case,good)["scoring_method"], "wrapped")
        for bad in ("Output: ab","print('Ab')", "Ab or CD", "\x60\x60\x60python\nAb\n\x60\x60\x60"):
            self.assertEqual(e.score(case,bad),0)

    def test_new_limits(self):
        expected = dict(math=96,code=128,summary=96,translation=64,reasoning=64,knowledge=32,context=48)
        for case in e.cases():
            self.assertEqual(case["limit"],expected[case["task"]])

    def test_sealed_and_duplicate(self):
        data = e.cases()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"cases.json"
            p.write_text(json.dumps(data+[dict(data[0],id="other",prompt="New",group_id="reserved",split="test")]))
            self.assertEqual(len(e.cases(p)),30)
            data[-1]["group_id"]=data[0]["group_id"]
            p.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                e.cases(p)
