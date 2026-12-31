import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aqos import core
from benchmarks import checkpoint as cp, evaluation, study


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root/"studies"/"123"
        self.cp = self.root/"checkpoints"/"123"
        self.folder.mkdir(parents=True)
        self.cp.mkdir(parents=True)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(core, "LOCAL", self.root))
        rows = study.candidates(core.bank("config/bank.json"), ["q4", "q8"], ["cpu"], {})
        cases = evaluation.cases()
        self.config = dict(schema=study.SCHEMA, rows=rows, cases=cases, repeats=2,
                           seed=42, profiles={}, planned=4*len(cases))
        cp.save(self.folder/"inputs.json", self.config)
        self.collect(self.folder, stop=3)
        self.state = cp.seal(self.folder, self.cp, self.config, 3)

    def collect(self, folder, start=0, stop=None):
        c = self.config
        position = iter(range(start, c["planned"]))
        return study.collect(c["rows"], c["cases"], c["repeats"], folder, {}, None,
                             probe=lambda: dict(free_mb=1, total_mb=8000, cpu_pct=10),
                             execute=self.fail, completed=start,
                             pause_requested=lambda: next(position) == stop)

    def test_same_order_as_uninterrupted_across_two_pauses(self):
        expected = self.root/"reference"
        self.collect(expected)
        with patch.object(cp, "check_inventory"):
            _, state = cp.verify(self.folder, self.cp)
            self.assertEqual(state["slots"], 6)
            done = self.collect(self.folder, state["groups"], 10)
            cp.seal(self.folder, self.cp, self.config, done)
            _, state = cp.verify(self.folder, self.cp)
            self.collect(self.folder, state["groups"])
        for name in cp.FILES[1:]:
            self.assertEqual((self.folder/name).read_bytes(), (expected/name).read_bytes())

    def test_partial_duplicate_reordered_and_unterminated_attempts(self):
        path = self.folder/"attempts.jsonl"
        lines = path.read_bytes().splitlines(keepends=True)
        for payload in (b"".join(lines[:-1]), b"".join(lines+lines[:1]),
                        b"".join(lines[::-1]), b"".join(lines).rstrip()):
            path.write_bytes(payload)
            with self.assertRaises(ValueError):
                cp.snapshot(self.folder, self.config)

    def test_changed_bytes_rejected_even_if_same_json(self):
        with (self.folder/"inputs.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Changed"):
            cp.verify(self.folder, self.cp)

    def test_preflight_failure_and_concurrent_launch(self):
        lock = self.cp/"running.lock"
        with patch.object(cp, "check_inventory", side_effect=ValueError("changed runtime")), \
                patch.object(study, "collect") as collect:
            with self.assertRaisesRegex(ValueError, "changed runtime"):
                cp.run("resume", "123")
            self.assertFalse(lock.exists())
            lock.touch()
            with self.assertRaises(FileExistsError):
                cp.run("resume", "123")
            collect.assert_not_called()
            self.assertTrue(lock.exists())
            self.assertEqual(cp.audit.read(self.cp/"paused.json"), self.state)

    def test_pause_signal_only_during_collection(self):
        with self.assertRaises(ValueError):
            cp.run("pause", "123")
        (self.cp/"running.lock").touch()
        cp.run("pause", "123")
        self.assertTrue((self.cp/"pause.request").exists())

    def test_completion_requires_all_groups_and_audit_before_retry(self):
        with patch.object(cp.subprocess, "run") as post:
            with self.assertRaises(ValueError):
                cp.finish(self.folder, self.config)
            post.assert_not_called()
            self.collect(self.folder, 3)
            cp.finish(self.folder, self.config)
            self.assertEqual([call.args[0][4] for call in post.call_args_list],
                             ["benchmarks.expanded_audit", "benchmarks.retry_skipped"])
            self.assertTrue(all(call.kwargs["check"] for call in post.call_args_list))
            self.assertTrue((self.folder/"summary.json").exists())
