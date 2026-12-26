import json
from pathlib import Path
import tempfile
import unittest
import evaluation as e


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
