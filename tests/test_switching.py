import unittest


from aqos import core
from benchmarks import switching, study
from tests.test_core import HW


class Switching(unittest.TestCase):
    def setUp(self):
        bank = [dict(r, ready=True, identity={"runtime":"fixture"}) for r in core.bank("config/bank.json")]
        self.rows = study.candidates(bank, ["q4","q8"], ["cpu"], {})

    def execute(self, row, first, *, followup, gpu_python):
        self.assertNotEqual(first["text"], followup["text"])
        r = dict(answer="4", tokens=1, device="cpu", worker_pid=1, runtime_version="fixture",
                 executed_id=row["id"], executed_model_id=row["model_id"],
                 executed_digest=row["sha256"], executed_format=row["format"])
        return dict(r, warm=r, cold_s=3, warm_elapsed_s=1, release_s=.25,
                    load_s=2, verification_s=.1, peak_mb=500)

    def test_transition(self):
        a,b = switching.sequence(self.rows, {}, 0, lambda:HW, self.execute)
        self.assertNotIn("transition_s",a)
        self.assertEqual(b["transition_s"],3.25)

    def test_skip_breaks_sequence(self):
        hw = iter([dict(HW, free_mb=10), HW])
        a,b = switching.sequence(self.rows, {}, 0, lambda:next(hw), self.execute)
        self.assertIn("skipped",a)
        self.assertIsNone(b["previous"])

    def test_worker_identity(self):
        def wrong(*args, **kw):
            r = self.execute(*args, **kw)
            r["warm"]["worker_pid"] = 3
            return r
        with self.assertRaises(core.WorkerFailure):
            list(switching.sequence(self.rows, {}, 0, lambda:HW, wrong))

    def test_one_load_two_requests(self):
        import io
        import json
        from unittest.mock import patch, Mock
        from aqos import worker
        model = Mock()
        model.tokenize.return_value = [1]
        model.create_chat_completion.return_value = [{"choices":[{"delta":{"content":"4"}}]}]
        runtime = Mock(__version__="fixture")
        runtime.Llama.return_value = model
        row = dict(self.rows[0], file=__file__)
        request = dict(config=row, text="first", limit=2, followup=dict(text="next", limit=2))
        with patch.dict("sys.modules", llama_cpp=runtime), patch("sys.stdin",io.StringIO(json.dumps(request))), \
                patch("sys.stdout",new_callable=io.StringIO) as out, patch.object(worker,"runtime_info",return_value={}), \
                patch.object(worker,"checksum",return_value=row["sha256"]):
            worker.main()
        result = json.loads(out.getvalue())
        runtime.Llama.assert_called_once()
        self.assertEqual(model.create_chat_completion.call_count,2)
        self.assertEqual(result["worker_pid"],result["warm"]["worker_pid"])
        self.assertEqual(result["warm"]["load_s"],0)
