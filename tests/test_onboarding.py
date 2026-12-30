from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch
from aqos import core
from aqos import onboarding as ob
from tests.test_core import HW


def variant(key, size, bits=4):
    return dict(id=key, family=key, model_id=key, state="missing", installed=False,
                downloadable=True, download_bytes=size, ram_mb=1000, bits=bits, ready=False)


class Onboarding(unittest.TestCase):
    def test_budget_and_memory(self):
        rows = [variant("a",100), variant("b",100,8), variant("c",20)]
        rows[-1]["ram_mb"] = 9000
        self.assertEqual(ob.recommend(rows,dict(HW,cpu_count=8),150), ["a"])
        self.assertTrue(rows[-1]["blocked"])
        report = dict(variants=rows,storage=dict(available_bytes=150))
        with patch("aqos.onboarding.scan",return_value=report):
            for ids in ([],["x"],["a","a"],["a","b"],["c"]):
                with self.assertRaises(ValueError):
                    ob.plan(ids)
            self.assertEqual(ob.plan(["a"]),rows[:1])

    @patch("aqos.core.hardware",return_value=HW)
    def test_selected_only_and_atomic_save(self, hardware):
        rows = [variant("a",10),variant("b",20)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(core,"LOCAL",Path(tmp)), \
             patch("aqos.artifacts.install") as install, patch("aqos.prepare.calibrate") as calibrate, \
             patch("aqos.core.bank",return_value=[dict(r,ready=True) for r in rows]):
            ob.provision(rows[:1],print)
            self.assertEqual(ob.preferences(),["a"])
            self.assertEqual(install.call_count,1)
            self.assertEqual(calibrate.call_args.args[0],["a"])
            calibrate.return_value=False
            with self.assertRaises(ValueError):
                ob.provision(rows[1:],print)
            self.assertEqual(ob.preferences(),["a"])

    def test_targeted_calibration_rejects_unknown_ids(self):
        with patch("aqos.core.bank", return_value=[]), patch("aqos.core.hardware", return_value={}), \
                patch("aqos.core.log"), patch("aqos.devices.PYTHON", Path(__file__)):
            self.assertFalse(ob.prepare.calibrate(["missing"], lambda _: None))
            self.assertFalse(ob.devices.calibrate(["missing"], lambda _: None))

    def test_old_gpu_profile_cannot_pass_new_calibration(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profiles.json"
            saved = {"baseline": {"runtime": "existing"}}
            with patch("aqos.devices.PYTHON", Path(__file__)), patch("aqos.devices.PROFILES", path), \
                    patch("aqos.devices.profiles", return_value=saved.copy()), \
                    patch("aqos.core.bank", return_value=[dict(id="larger", ready=False)]):
                self.assertFalse(ob.devices.calibrate(["larger"]))
            self.assertEqual(json.loads(path.read_text()), saved)

    def test_gpu_version_matches_saved_profiles(self):
        from aqos import devices
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"Lib/site-packages/llama_cpp_python-0.3.4.dist-info").mkdir(parents=True)
            with patch.object(devices,"PYTHON",root/"Scripts/python.exe"):
                self.assertEqual(devices.gpu_version(),"0.3.4")

    def test_gpu_tie_break(self):
        rows = [variant("a",0), dict(variant("b",0), gpu_ready=True)]
        self.assertEqual(ob.recommend(rows,dict(HW,cpu_count=8),0)[0],"b")

    def test_gpu_admission_and_cpu_retry(self):
        from aqos import devices
        row = dict(id="q4",ready=True,identity={"digest":"a"},context=4096,ram_mb=1000)
        hw = dict(HW,gpu=[dict(index=0,name="GPU",free_mb=2048,utilization_pct=10)])
        records = {"q4":dict(identity=row["identity"],name="GPU",vram_mb=1500)}
        self.assertTrue(devices.candidate(row,hw,records))
        self.assertFalse(devices.candidate(row,HW,records))
        self.assertFalse(devices.candidate(dict(row,identity={}),hw,records))
        with patch("aqos.devices.profiles",return_value=records), patch("aqos.core.hardware",return_value=hw), patch(
                "aqos.core.execute",side_effect=[core.WorkerFailure("failure"),dict(device="cpu")]) as execute:
            self.assertEqual(devices.run(row,core.analyze("hi"))["device"],"cpu")
            self.assertEqual(execute.call_count,2)
        hw["gpu"][0]["utilization_pct"]=95
        self.assertFalse(devices.candidate(row,hw,records))
        hw["gpu"][0].update(utilization_pct=0,free_mb=1000)
        self.assertFalse(devices.candidate(row,hw,records))

    def test_history_private_and_load_sensitive(self):
        rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
        a = core.analyze("calculate 2+2",history=[dict(role="user",content="private")])
        self.assertGreater(a["required"],core.analyze("calculate 2+2")["required"])
        self.assertEqual(core.rank(rows,a,dict(HW,cpu_pct=95))[0]["bits"],4)
        with patch("aqos.core.log") as log:
            core.route(dict(prompt="hello",history=a["history"]),probe=lambda:HW,registry=lambda:[])
            self.assertNotIn("private",str(log.call_args))

    @unittest.skipUnless(os.getenv("AQOS_HTTP_TEST")=="1","requires socket pairs")
    def test_chat_selection(self):
        from fastapi.testclient import TestClient
        from aqos.app import app
        with TestClient(app) as client, patch("aqos.core.log"):
            self.assertEqual(client.post("/setup",json={"ids":["q4"]}).status_code,403)
            self.assertEqual(client.post("/chat",json={"prompt":"hi","history":[{"role":"assistant","content":"x"}]}).status_code,422)
            with patch("aqos.onboarding.preferences",return_value=[]):
                self.assertEqual(client.post("/chat",json={"prompt":"hello"}).status_code,409)
            rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]
            def dispatch(data,choose,registry,run):
                self.assertEqual([r["id"] for r in registry()],["q8"])
                self.assertEqual(data["history"],[])
                return dict(answer="ok")
            with patch("aqos.onboarding.preferences",return_value=["q8"]), patch("aqos.core.bank",return_value=rows), patch("aqos.core.route",side_effect=dispatch):
                reply=client.post("/chat",json=dict(prompt="hi",history=[dict(role="user",content="x"*4500),dict(role="assistant",content="hi")]))
                self.assertEqual(reply.json()["omitted_pairs"],1)
