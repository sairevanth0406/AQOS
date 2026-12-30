import json
from pathlib import Path
import tempfile
import unittest
from benchmarks import experiment as e
from aqos import core
from tests.test_core import HW

class Experiment(unittest.TestCase):
    def test_tree(self):
        tree = e.fit([([1],"low"),([2],"low"),([5],"high")])
        self.assertEqual(e.predict(tree,[4]),"high")
        self.assertEqual(e.predict(tree,[1]),"low")

    def test_replay(self):
        rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
        cases = json.loads(Path("data/workload.json").read_text())
        lookup = {case["context"]+("\n\n" if case["context"] else "")+case["prompt"]:
                  case["reference"] for case in cases}
        def fake(row,a):
            answer = lookup[a["text"]] if row["bits"]==8 else "wrong"
            return dict(answer=answer,elapsed_s=1,peak_mb=100)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"trials.jsonl"
            e.collect(rows,cases,2,path,fake,lambda: HW)
            groups = [json.loads(s) for s in path.read_text().splitlines()]
        self.assertEqual(len(groups),72)
        self.assertEqual(sum(len(g["trials"]) for g in groups),144)
        self.assertEqual(set(g["task"] for g in groups),set(core.TASKS))
        tree,report = e.evaluate(groups,rows)
        self.assertEqual(report["f16"]["failure_rate"],.5)
        self.assertEqual(report["learned"]["quality"],.5)
        self.assertEqual(report["learned"]["failure_rate"],0)
        for g in groups:
            if g["split"]=="validation":
                g["trials"]={}
        with self.assertRaises(ValueError):
            e.evaluate(groups,rows)
