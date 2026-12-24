import tempfile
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
        script.write_text('import json,sys; print(json.dumps({"answer":json.load(sys.stdin)["text"]}))')
        with patch("core.psutil.virtual_memory",return_value=type("Mem",(),{"available":2**30})):
            result = core.execute(self.rows[0],core.analyze("hello"),str(script))
        self.assertEqual(result["answer"],"hello")
        self.assertGreater(result["elapsed_s"],0)

    def test_missing(self):
        result = core.route(dict(prompt="hello"),probe=lambda:HW,registry=lambda:[])
        self.assertIn("error",result)
