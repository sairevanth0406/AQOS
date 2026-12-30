import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from aqos import core
from aqos import registry

HW = dict(free_mb=4000,total_mb=8000,cpu_pct=10)

def generation(row, answer="4"):
    return dict(answer=answer, executed_model_id=row["model_id"], executed_id=row["id"], executed_digest=row["sha256"],
                executed_format=row["format"])


class Routing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        local = patch.object(core,"LOCAL",self.path)
        local.start()
        self.addCleanup(local.stop)
        self.rows = [dict(r,ready=True) for r in core.bank("config/bank.json")]

    def test_capacity(self):
        a = core.analyze("calculate 2+2")
        self.assertEqual(core.rank(self.rows,a,HW)[0]["id"],"f16")
        self.assertEqual(core.rank(self.rows,a,HW,1100)[0]["id"],"q4")
        self.assertFalse(core.rank(self.rows,core.analyze("a"*5000),HW))

    def test_calibrated_capacity(self):
        row = self.rows[-1]
        a = core.analyze("hello")
        exact = dict(HW, free_mb=row["ram_mb"] + 512)
        self.assertTrue(core.feasible(row, a, exact))
        self.assertFalse(core.feasible(row, a, dict(exact, free_mb=exact["free_mb"]-1)))
        self.assertFalse(core.feasible(row, a, HW, row["ram_mb"]-1))
        for free in (None, -1, float("nan"), 9000, 511):
            self.assertEqual(core.budget(dict(HW, free_mb=free)), 0)
        self.assertEqual(core.calibrated_ram(1000, 500), 1000)
        self.assertEqual(core.calibrated_ram(1000, 1001), 1152)
        self.assertFalse(core.feasible(dict(row, device="cuda"), a, HW))
        self.assertFalse(core.feasible(dict(row, vram_mb=1), a, HW))

    def test_recheck_before_launch(self):
        probes = iter([HW, dict(HW, free_mb=1800), HW])
        ran = []
        def run(row, a):
            ran.append(row["id"])
            return generation(row)
        event = core.route(dict(prompt="calculate 2+2"), run=run,
                           probe=lambda:next(probes), registry=lambda:self.rows)
        self.assertEqual(ran, ["q8"])
        self.assertTrue(event["attempts"][0]["skipped"])
        self.assertEqual(event["attempts"][0]["available_mb"], 1288)

    def test_fallback(self):
        def run(row,a):
            if row["id"] == "q8":
                raise RuntimeError("failed")
            return generation(row, "secret answer")
        probes = iter([HW,dict(HW,free_mb=1600),HW,HW])
        event = core.route(dict(prompt="calculate secret"),run=run,
                           probe=lambda:next(probes),registry=lambda:self.rows)
        self.assertEqual(event["selected"],"q4")
        self.assertEqual(len(event["attempts"]),3)
        self.assertNotIn("secret",(self.path/"requests.jsonl").read_text())

    def test_worker(self):
        script = self.path/"fake.py"
        script.write_text('import json,sys; d=json.load(sys.stdin); c=d["config"]; print(json.dumps(dict(answer=d["text"],worker_peak_bytes=536870912,worker_cpu_s=0.1, executed_model_id=c["model_id"],executed_id=c["id"],executed_format=c["format"],executed_digest=c["sha256"])))')
        with patch("aqos.core.psutil.virtual_memory",return_value=type("Mem",(),{"available":2**30})):
            result = core.execute(self.rows[0],core.analyze("hello"),str(script))
            self.assertGreaterEqual(result["peak_mb"], 512)
            self.assertGreater(result["cpu_pct"], 0)
        self.assertEqual(result["answer"],"hello")
        self.assertGreater(result["elapsed_s"],0)

    def test_reject_wrong_identity_before_fallback(self):
        for key in ("executed_model_id","executed_id", "executed_digest", "executed_format"):
            def run(row, a):
                if row["id"] == "f16":
                    return {**generation(row, "private"), key:"wrong"}
                return generation(row)
            event = core.route(dict(prompt="calculate 2+2"), run=run,
                               probe=lambda:HW, registry=lambda:self.rows)
            self.assertEqual(event["initial_choice"], "f16")
            self.assertEqual(event["selected"], "q8")
            self.assertEqual(event["metrics"]["executed_id"], "q8")
            self.assertEqual([x["status"] for x in event["attempts"]], ["failed","verified"])
            self.assertNotIn("private", json.dumps(event))

    def test_exhaustion_is_bounded(self):
        def run(row, a):
            if row["id"] == "q4":
                raise RuntimeError("private")
            return generation(row, " ") if row["id"] == "q8" else None
        event = core.route(dict(prompt="hello"), run=run, probe=lambda:HW,
                           registry=lambda:self.rows*2)
        self.assertEqual([x["id"] for x in event["attempts"]], ["q4","q8","f16"])
        self.assertIn("error", event)
        self.assertNotIn("answer", event)
        self.assertNotIn("private", (self.path/"requests.jsonl").read_text())

    def test_timeout_reaps_interpreter(self):
        script = self.path/"slow.py"
        pid = self.path/"pid"
        script.write_text("import os,time,pathlib; pathlib.Path(__file__).with_name('pid').write_text(str(os.getpid())); time.sleep(20)")
        with self.assertRaisesRegex(core.WorkerFailure, "Timeout"):
            core.execute(self.rows[0], core.analyze("hello"), str(script), timeout=1.5)
        self.assertFalse(core.psutil.pid_exists(int(pid.read_text())))

    def test_worker_failure_modes(self):
        script = self.path/"bad.py"
        for code, message in [("print('bad')", "Malformed"), ("raise SystemExit(1)", "GGUF")]:
            script.write_text(code)
            with self.assertRaisesRegex(core.WorkerFailure, message):
                core.execute(self.rows[0], core.analyze("hello"), str(script))

    def test_cleanup_failure_stops_retries(self):
        def run(row, a):
            raise core.WorkerFailure("Worker cleanup failed")
        event = core.route(dict(prompt="hello"), run=run, probe=lambda:HW, registry=lambda:self.rows)
        self.assertEqual(len(event["attempts"]), 1)
        self.assertIn("error", event)

    def test_exact_pin_never_substitutes(self):
        def fail(row, a):
            raise RuntimeError("failed")
        for key in ("q8", "unknown"):
            event = core.route(dict(prompt="hello",variant_id=key),run=fail,
                               probe=lambda:HW, registry=lambda:self.rows)
            self.assertIn("error", event)
            self.assertEqual([x["id"] for x in event["attempts"]], ["q8"] if key=="q8" else [])

    def test_template_and_context(self):
        from aqos import worker
        from unittest.mock import Mock
        model = Mock(chat_format="chat_template.default",
                     metadata={"tokenizer.chat_template":"hello", "general.architecture":"test"})
        model.n_ctx.return_value = 4096
        model._model.n_ctx_train.return_value = 8192
        self.assertEqual(len(worker.runtime_info(model, 4096)["template_sha256"]), 64)
        with self.assertRaisesRegex(ValueError,"Context"):
            worker.runtime_info(model, 8192)
        model.metadata.clear()
        with self.assertRaisesRegex(ValueError,"template"):
            worker.runtime_info(model, 4096)

    def test_cross_family(self):
        from aqos import artifacts
        small = [dict(r, ready=True) for r in artifacts.catalog() if r['family']=='SmolLM2']
        rows = self.rows + small
        a = core.analyze("hello")
        self.assertEqual(core.rank(rows,a,HW)[0]["id"], "q4")
        self.assertEqual(core.rank(rows,a,HW,900)[0]["id"], small[0]["id"])
        self.assertEqual(core.rank(rows,a,HW,preferred_model=small[0]["model_id"])[0]["id"], small[0]["id"])
        def run(row, a):
            result = generation(row)
            if row["model_id"] == small[0]["model_id"]:
                result["executed_model_id"] = "wrong-family"
            return result
        event = core.route(dict(prompt="hello", preferred_model=small[0]["model_id"]),
                           run=run, probe=lambda:HW, registry=lambda:rows)
        self.assertTrue(event["crossed_model"])
        self.assertEqual(event["selected"], "q4")
        self.assertEqual([x["status"] for x in event["attempts"]], ["failed","failed","verified"])

    def test_missing(self):
        result = core.route(dict(prompt="hello"),probe=lambda:HW,registry=lambda:[])
        self.assertIn("error",result)

    def test_wrong_worker_identity_and_timeout(self):
        script = self.path/"wrong.py"
        script.write_text('print(\'{"answer":"valid text","executed_id":"wrong"}\')')
        with patch("aqos.core.psutil.virtual_memory",return_value=type("Mem",(),{"available":2**30})):
            with self.assertRaisesRegex(RuntimeError,"identity mismatch"):
                core.execute(self.rows[0],core.analyze("hello"),str(script))
            script.write_text("import time;time.sleep(10)")
            with self.assertRaisesRegex(RuntimeError,"Timeout"):
                core.execute(self.rows[0],core.analyze("hello"),str(script),timeout=.15)

    def test_readiness_expires(self):
        model = self.path/"fake.gguf"
        model.write_bytes(b"GGUF"+bytes(2048))
        manifest = self.path/"registry.json"
        row = dict(registry.load()[0],file=str(model))
        manifest.write_text(json.dumps([row]))
        with patch("aqos.core.runtime_version",return_value="fixture"):
            self.assertFalse(core.bank(manifest)[0]["ready"])
            self.assertTrue(core.bank(manifest,preflight=True)[0]["ready"])
            record = {"identity":core.identity(row),"peak_mb":2000,"profile":core.PROFILE}
            (self.path/"approved.json").write_text(json.dumps({"f16":record}))
            for bad in (dict(record, profile="old"), dict(record, peak_mb=float("inf")),
                        dict(record, peak_mb=True)):
                (self.path/"approved.json").write_text(json.dumps({"f16":bad}))
                self.assertFalse(core.bank(manifest)[0]["ready"])
            (self.path/"approved.json").write_text(json.dumps({"f16":record}))
            approved = core.bank(manifest)[0]
            self.assertTrue(approved["ready"])
            self.assertGreater(approved["ram_mb"],2000)
            model.write_bytes(b"GGUF"+bytes(2049))
            self.assertFalse(core.bank(manifest)[0]["ready"])
            row["format"] = "Q4_K_M"
            manifest.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):
                core.bank(manifest)
