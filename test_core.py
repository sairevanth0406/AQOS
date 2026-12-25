import tempfile
import json
import unittest
from pathlib import Path
from unittest.mock import patch
import core

HW = dict(free_mb=4000,total_mb=8000,cpu_pct=10)

class Routing(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        local = patch.object(core,"LOCAL",self.path)
        local.start()
        self.addCleanup(local.stop)
        self.rows = [dict(r,ready=True) for r in core.bank()]

    def test_capacity(self):
        a = core.analyze("calculate 2+2")
        self.assertEqual(core.rank(self.rows,a,HW)[0]["id"],"f16")
        self.assertEqual(core.rank(self.rows,a,HW,1100)[0]["id"],"q4")
        self.assertFalse(core.rank(self.rows,core.analyze("a"*5000),HW))

    def test_fallback(self):
        def run(row,a):
            if row["id"] == "q8":
                raise RuntimeError("failed")
            return dict(answer="secret answer")
        probes = iter([HW,dict(HW,free_mb=1600),HW,HW])
        event = core.route(dict(prompt="calculate secret"),run=run,
                           probe=lambda:next(probes),registry=lambda:self.rows)
        self.assertEqual(event["selected"],"q4")
        self.assertEqual(len(event["attempts"]),3)
        self.assertNotIn("secret",(self.path/"requests.jsonl").read_text())

    def test_worker(self):
        script = self.path/"fake.py"
        script.write_text('import json,sys; d=json.load(sys.stdin); c=d["config"]; print(json.dumps(dict(answer=d["text"],worker_peak_bytes=536870912,worker_cpu_s=0.1, executed_id=c["id"],executed_format=c["format"],executed_digest=c["sha256"])))')
        with patch("core.psutil.virtual_memory",return_value=type("Mem",(),{"available":2**30})):
            result = core.execute(self.rows[0],core.analyze("hello"),str(script))
            self.assertGreaterEqual(result["peak_mb"], 512)
            self.assertGreater(result["cpu_pct"], 0)
        self.assertEqual(result["answer"],"hello")
        self.assertGreater(result["elapsed_s"],0)

    def test_missing(self):
        result = core.route(dict(prompt="hello"),probe=lambda:HW,registry=lambda:[])
        self.assertIn("error",result)

    def test_wrong_worker_identity_and_timeout(self):
        script = self.path/"wrong.py"
        script.write_text('print(\'{"answer":"valid text","executed_id":"wrong"}\')')
        with patch("core.psutil.virtual_memory",return_value=type("Mem",(),{"available":2**30})):
            with self.assertRaisesRegex(RuntimeError,"identity mismatch"):
                core.execute(self.rows[0],core.analyze("hello"),str(script))
            script.write_text("import time;time.sleep(10)")
            with self.assertRaisesRegex(RuntimeError,"Timeout"):
                core.execute(self.rows[0],core.analyze("hello"),str(script),timeout=.15)

    def test_readiness_expires(self):
        model = self.path/"fake.gguf"
        model.write_bytes(b"GGUF"+bytes(2048))
        registry = self.path/"registry.json"
        row = dict(self.rows[0],file=str(model))
        registry.write_text(json.dumps([row]))
        with patch("core.runtime_version",return_value="fixture"):
            self.assertFalse(core.bank(registry)[0]["ready"])
            self.assertTrue(core.bank(registry,preflight=True)[0]["ready"])
            record = {"identity":core.identity(row),"peak_mb":2000}
            (self.path/"approved.json").write_text(json.dumps({"f16":record}))
            approved = core.bank(registry)[0]
            self.assertTrue(approved["ready"])
            self.assertGreater(approved["ram_mb"],2000)
            model.write_bytes(b"GGUF"+bytes(2049))
            self.assertFalse(core.bank(registry)[0]["ready"])
            row["format"] = "Q4_K_M"
            registry.write_text(json.dumps([row]))
            with self.assertRaises(ValueError):
                core.bank(registry)
