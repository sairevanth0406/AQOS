import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from benchmarks import retry_skipped as job


class RetryTests(unittest.TestCase):
    def setUp(self):
        self.item = dict(case="a", repeat=2, candidate="q4@cuda", requested_device="cuda",
                         skipped=True, error="busy", budget=32, schema="aqos-pilot-2")
        self.case = dict(id="a", split="validation", limit=32)
        self.row = dict(id="q4@cuda", target="cuda")

    def test_only_explicit_skips(self):
        success = dict(case="a", repeat=0, candidate="q4@cuda")
        failed = dict(success, repeat=1, error="timeout")
        self.assertEqual(job.select([success, failed, self.item]), [self.item])
        for bad in ([self.item]*2, [dict(self.item, executed_id="q4")]):
            with self.assertRaises(ValueError):
                job.select(bad)

    def test_identity_and_split_guards(self):
        for item, case in [(dict(self.item, budget=10), self.case),
                           (dict(self.item, requested_device="cpu"), self.case),
                           (self.item, dict(self.case, split="test"))]:
            with self.assertRaises(ValueError):
                job.retry(item, case, self.row, {}, None)

    def test_retry_exact_slot(self):
        with patch.object(job.study, "analyze_case", return_value={}), \
                patch.object(job.study, "attempt", return_value=dict(quality=1)) as attempt:
            result = job.retry(self.item, self.case, self.row, {}, Mock(reason=None),
                               hardware=lambda: {"cpu_pct": 10})
            self.assertEqual(result["repeat"], 2)
            self.assertEqual(result["candidate"], "q4@cuda")
            self.assertEqual(attempt.call_args.args[:3], (self.row, {}, self.case))

    def test_defer_only_unlaunched(self):
        config = dict(cases=[self.case], rows=[self.row], profiles={})
        with tempfile.TemporaryDirectory() as tmp, patch.object(job.time, "sleep"), \
                patch.object(job, "retry", side_effect=[dict(skipped=True, error="busy"),
                             dict(candidate="q4@cuda", error="failure"),
                             dict(candidate="q4@cuda", quality=1)]) as call:
            out = Path(tmp)
            results = job.collect(config, [self.item, dict(self.item, repeat=1)], out, None)
            self.assertEqual([c.args[0]["repeat"] for c in call.call_args_list], [2, 1, 2])
            self.assertEqual(len(results), 2)
            self.assertEqual(results, [json.loads(x) for x in (out/"attempts.jsonl").read_text().splitlines()])

    def test_incomplete_source_never_launches(self):
        with patch.object(job, "core") as core, tempfile.TemporaryDirectory() as tmp, \
                patch("sys.argv", ["retry_skipped", "123"]), patch.object(job, "collect") as collect:
            core.LOCAL = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                job.main()
            collect.assert_not_called()
