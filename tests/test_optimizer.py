import unittest

from benchmarks import optimizer
from tests.test_core import HW


class OptimizerTests(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(id=k, ram_mb=1000, sha256=k) for k in ("a","b")]
        self.group = dict(hardware=HW, cap=None, heuristic=["a","b"])
        self.est = {k:dict(quality=.8, elapsed_s=t, peak_mb=900, failure=0)
                    for k,t in zip(("a","b"),(8,3))}

    def choose(self, **kwargs):
        return optimizer.decide(self.group,self.rows,self.est,**kwargs)

    def test_reuse_and_release(self):
        events = [dict(candidate="a",digest="a",runtime="x",order=i,
                       warm_s=2,cold_s=8,release_s=.5) for i in (0,1)]
        self.assertEqual(self.choose()["selected"],"b")
        resident = optimizer.residence(events,"a",self.rows)
        result = self.choose(resident=resident)
        self.assertEqual(result["selected"],"a")
        self.assertEqual([r["seconds"] for r in result["ranking"]],[2,3.5])
        events[0]["digest"] = "wrong"
        with self.assertRaises(ValueError):
            optimizer.residence(events,"a",self.rows)

    def test_constraints(self):
        self.rows[1].update(target="cuda",estimated_vram_mb=900)
        self.assertEqual(self.choose()["selected"],"a")
        self.group["hardware"] = dict(HW,gpu=[dict(free_mb=1412,utilization_pct=80)])
        self.assertEqual(self.choose()["selected"],"a")
        self.group["cap"] = 999
        self.assertIsNone(self.choose()["selected"])

    def test_preferences_and_fallback(self):
        self.est["a"]["quality"] += .08
        self.assertEqual(self.choose(profile="quality")["selected"],"a")
        self.assertEqual(self.choose(profile="latency")["selected"],"b")
        self.est["b"]["quality"] = float("nan")
        self.assertEqual(self.choose()["reason"],"heuristic fallback")
        self.group["heuristic"] = ["a"]
        self.assertEqual(self.choose()["reason"],"balanced")

    def test_resident_report(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from aqos import core
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            choice = dict(case="probe", repeat=0, cap=None,
                          candidates=[dict(id=k,estimates=v) for k,v in self.est.items()])
            report = dict(choices=[choice],bank=core.signature(self.rows))
            group = dict(self.group,id="probe",repeat=0,split="validation")
            events = [dict(candidate="a",digest="a",runtime="x",order=i,
                           warm_s=2,cold_s=8,release_s=.5) for i in (0,1)]
            (run/"inputs.json").write_text(json.dumps(dict(rows=self.rows)))
            (run/"predictor_report.json").write_text(json.dumps(report))
            (run/"trials.jsonl").write_text(json.dumps(group))
            path = run/"events.jsonl"
            path.write_text(chr(10).join(map(json.dumps,events)))
            with patch("sys.argv",["optimizer",folder,str(path),"--current","a"]):
                optimizer.main()
            data = json.loads((run/"residence_scenario.json").read_text())
            self.assertEqual(data["comparisons"][0]["scenario"]["selected"],"a")
