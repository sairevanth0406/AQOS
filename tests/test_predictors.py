import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

from aqos import core
from benchmarks import experiment
from benchmarks import predictors
from tests.test_core import HW


class PredictorTests(unittest.TestCase):
    def test_group_separation(self):
        a = dict(id="a",group_id="pair",split="train")
        b = dict(id="b",group_id="pair",split="validation")
        with self.assertRaisesRegex(ValueError,"cross"):
            experiment.partition([a,b])
        with self.assertRaisesRegex(ValueError,"Only training"):
            predictors.fit([b],[])

    def test_replay_no_leakage(self):
        rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
        cases = json.loads(Path("data/workload.json").read_text())
        cases.append(dict(id="sealed",split="test"))
        references = {core.analyze(c["prompt"],c["context"])["text"]:c["reference"]
                      for c in cases if c["split"] != "test"}
        def fixture(row,a):
            return dict(answer=references[a["text"]] if row["id"]=="q8" else "incorrect",
                        elapsed_s=row["bits"]/2,peak_mb=row["ram_mb"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"trials.jsonl"
            experiment.collect(rows,cases,2,path,fixture,lambda:HW)
            groups = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertFalse(any(g["id"]=="sealed" for g in groups))
        with patch.object(predictors,"fit",wraps=predictors.fit) as fit:
            report = predictors.evaluate(groups+[dict(id="sealed",split="test")],rows)
            self.assertEqual({g["split"] for g in fit.call_args.args[0]}, {"train"})
        self.assertEqual(report["validation_groups"],24)
        self.assertEqual(report["constant_targets"],["failure"])
        self.assertEqual(report["policies"]["optimizer"]["quality"],.5)
        for choice in report["choices"]:
            self.assertEqual(choice["selected"],"q4" if choice["cap"] else "q8")
        self.assertIn("adaptive_balanced", report["policies"])
        self.assertEqual(len(report["choices"][0]["adaptive"]),3)
        json.dumps(report,allow_nan=False)

    def test_failure_and_skip(self):
        row = dict(id="f16", bits=16, ram_mb=1900)
        g = dict(x=[0]*12, hardware=HW, trials={"f16":{"error":"timeout"}})
        self.assertEqual(list(predictors.observations([g],[row]))[0][2],{"failure":1})
        g["trials"]["f16"]["skipped"] = True
        self.assertEqual(list(predictors.observations([g],[row])),[])

    def test_memory_and_failure_cost(self):
        p = dict(quality=.9,elapsed_s=3,peak_mb=1000,failure=0)
        base = predictors.utility(p,HW,None)
        self.assertLess(predictors.utility(p,dict(HW,free_mb=1900),None),base)
        self.assertLess(predictors.utility(dict(p,failure=.4),HW,None),base)
