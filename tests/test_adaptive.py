import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aqos import adaptive, core, devices
from benchmarks import bundle, predictors, study
from tests.test_core import generation, HW


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.local = Path(temp.name)
        self.enterContext(patch.object(core,"LOCAL",self.local))
        self.enterContext(patch.dict(os.environ,AQOS_POLICY_PROFILE="balanced"))
        self.rows = [dict(r,ready=True,identity=dict(runtime="test",id=r["id"]))
                     for r in core.bank("config/bank.json") if r["id"] in ("q4","q8")]
        rows = study.candidates(self.rows,["q4","q8"],["cpu"],{})
        features = list(predictors.feature_names(rows[0]))
        self.data = dict(version=bundle.VERSION, schema=study.SCHEMA, features=features,
                         eligible=["balanced"], rows=rows,profiles={},
                         models=dict(quality=dict(base=0.,rate=1.,trees=[[features.index("bits"),6,.1,.9]]),
                                     elapsed_s=2.,peak_mb=900.,failure=0.))
        (self.local/"predictors").mkdir()
        self.write()

    def write(self):
        raw = json.dumps(self.data).encode()
        key = hashlib.sha256(raw).hexdigest()
        os.environ["AQOS_POLICY_ID"] = key
        self.path = self.local/"predictors"/(key+".json")
        self.path.write_bytes(raw)

    def route(self, **kwargs):
        def fake(row,a,force_cpu=False):
            return dict(generation(row),device="cpu" if force_cpu else "cuda")
        return core.route(dict(prompt="hi",**kwargs),registry=lambda:self.rows,
                          probe=lambda:HW,run=fake,policy=adaptive.plan)

    def test_cpu_choice_and_exact_pin(self):
        event = self.route()
        self.assertEqual(event["selected"],"q8")
        self.assertEqual(event["metrics"]["device"],"cpu")
        self.assertEqual(self.route(variant_id="q4")["selected"],"q4")
        self.assertNotIn("adaptive",self.route(preferred_model=self.rows[0]["model_id"]))

    def test_missing_or_corrupt(self):
        self.path.unlink()
        self.assertEqual(self.route()["selected"],"q4")
        self.path.write_text("corrupt")
        self.assertEqual(self.route()["selected"],"q4")
        del os.environ["AQOS_POLICY_ID"]
        self.assertNotIn("adaptive",self.route())

    def test_stale_and_unqualified(self):
        self.rows[0]["ram_mb"] += 1
        self.assertEqual(self.route()["adaptive"]["status"],"inventory changed")
        self.data["eligible"] = []
        self.write()
        self.assertEqual(self.route()["adaptive"]["status"],"profile not qualified")

    def test_cpu_override_does_not_call_gpu(self):
        with patch.object(core,"hardware",return_value=HW), patch.object(core,"execute") as run, \
                patch.object(devices,"profiles") as profiles:
            a = core.analyze("hi")
            devices.run(self.rows[0],a,force_cpu=True)
            run.assert_called_once_with(self.rows[0],a)
            profiles.assert_not_called()

    def test_chat_path_and_retry(self):
        from aqos import app
        calls = []
        def fake(row,a,force_cpu=False):
            calls.append((row["id"],force_cpu))
            if force_cpu:
                raise core.WorkerFailure("Timeout")
            return dict(generation(row),device="cpu")
        original = core.route
        def dispatch(*args,**kwargs):
            return original(*args,probe=lambda:HW,**kwargs)
        with patch.object(app.onboarding,"preferences",return_value=["q4","q8"]), \
                patch.object(core,"bank",return_value=self.rows), patch.object(core,"route",dispatch), \
                patch.object(devices,"run",fake):
            response = app.chat(app.Chat(prompt="hello"))
        self.assertEqual(calls,[("q8",True),("q4",False)])
        self.assertEqual(json.loads(response.body)["selected"],"q4")

    def test_cuda_rechecks_and_rollback(self):
        profiles = {r["id"]:dict(identity=r["identity"],name="fixture",runtime="gpu",vram_mb=900)
                    for r in self.rows}
        self.data["profiles"] = profiles
        self.data["rows"] = study.candidates(self.rows,["q4","q8"],["cpu","cuda"],profiles)
        self.data["models"]["quality"]["trees"][0][0] = self.data["features"].index("cuda")
        self.write()
        hw = dict(HW,gpu=[dict(index=0,name="fixture",total_mb=4096,free_mb=4000,utilization_pct=1)])
        analysis = core.analyze("hi")
        with patch.object(devices,"profiles",return_value=profiles):
            self.assertEqual(adaptive.plan(self.rows,analysis,hw)["target"],"cuda")
            hw["gpu"][0]["utilization_pct"] = 95
            self.assertEqual(adaptive.plan(self.rows,analysis,hw)["target"],"cpu")
            profiles["q4"]["runtime"] = "new"
            self.assertEqual(adaptive.plan(self.rows,analysis,hw)["status"],"CUDA profile changed")

    def test_validation_gate(self):
        rows = [dict(id="a"),dict(id="b")]
        def metrics(score):
            return dict(score=score,quality=.8,failure_rate=0)
        policies = {k:metrics(.4) for k in ("a","b","heuristic")}
        policies.update(adaptive_quality=metrics(.4),adaptive_latency=metrics(.5),
                        adaptive_balanced=metrics(.6))
        policies["adaptive_latency"]["quality"] = .5
        self.assertEqual(bundle.eligible(dict(policies=policies),rows),["balanced"])
        policies["adaptive_balanced"]["failure_rate"] = .1
        self.assertEqual(bundle.eligible(dict(policies=policies),rows),[])
