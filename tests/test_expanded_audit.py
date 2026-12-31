import tempfile
import unittest
from pathlib import Path
from benchmarks import expanded_audit as audit


class ExpandedAuditTests(unittest.TestCase):
    def test_attempt_integrity(self):
        config = dict(schema="test", cases=[dict(id="a", limit=12)], planned=1)
        groups = [dict(id="a", repeat=0, trials={"q":dict(quality=1)})]
        trial = dict(schema="test", case="a", repeat=0, candidate="q", quality=1, budget=12)
        audit.validate_slots(config, groups, [trial])
        for bad in ([], [trial, trial], [dict(trial, quality=0)], [dict(trial, budget=10)]):
            with self.assertRaises(ValueError):
                audit.validate_slots(config, groups, bad)

    def test_scoring_and_skips(self):
        trial = dict(quality=1, strict_quality=0, elapsed_s=2, truncated=False, finish_reason="stop")
        records = [trial, dict(trial, strict_quality=1, truncated=True, finish_reason="length"),
                   dict(error="skip", skipped=True), dict(error="timeout")]
        s = audit.describe(records)
        self.assertEqual([s[k] for k in ("success","skipped","failed","truncated","changed")],
                         [2, 1, 1, 1, 1])
        self.assertEqual(s["strict_quality"], .5)
        self.assertNotIn("elapsed_s", audit.describe(records[2:]))

    def test_replace_only_pending_run(self):
        with tempfile.TemporaryDirectory() as root:
            spec = Path(root)/"SPEC.md"
            spec.write_text("start " + audit.marker("42") + " end")
            with self.assertRaises(ValueError):
                audit.update(spec, "43", "wrong")
            audit.update(spec, "42", "done")
            self.assertEqual(spec.read_text(), "start done end")
            with self.assertRaises(ValueError):
                audit.update(spec, "42", "duplicate")
