import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from aqos import core
from benchmarks import checkpoint as cp, evaluation, reduced, study
from tests.test_core import generation, HW


def fake(row, analysis, gpu_python, sample):
    return dict(generation(row), device="cpu", runtime_version="test", peak_mb=900,
                elapsed_s=1, first_s=.2, content_tokens=1, tokens_s=5)


class ReducedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(core, "LOCAL", root))
        self.enterContext(patch.object(cp, "check_manifest"))
        self.inventory = self.enterContext(patch.object(cp, "check_inventory"))
        self.monitor = self.enterContext(patch.object(reduced.vram, "Monitor"))
        self.probe = self.enterContext(patch.object(core, "hardware", return_value=HW))
        self.execute = self.enterContext(patch.object(core, "execute", side_effect=fake))
        self.folder = root/"studies"/"123"
        self.checkpoint = root/"checkpoints"/"123"
        self.output = root/"reduced"/"123"
        self.folder.mkdir(parents=True)
        self.checkpoint.mkdir(parents=True)
        bank = [dict(r, ready=True, identity={"runtime": "test"})
                for r in core.bank("config/bank.json")]
        rows = study.candidates(bank, ["q4", "q8"], ["cpu"], {})
        cases = evaluation.cases()[:4]
        config = dict(schema=study.SCHEMA, rows=rows, cases=cases, repeats=3, seed=42,
                      profiles={}, planned=24, development_sha256="fixture")
        cp.save(self.folder/"inputs.json", config)
        study.collect(rows, cases, 3, self.folder, {}, Mock(), lambda: HW, fake,
                      pause_requested=Mock(side_effect=[False, True]))
        self.state = cp.seal(self.folder, self.checkpoint, config, 1)
        self.before = reduced.run("plan", "123")

    def test_offline_only_and_frozen_source(self):
        self.assertEqual(self.before["pending"], 6)
        self.assertEqual(self.before["original_covered"], 2)
        with self.assertRaises(ValueError):
            reduced.run("plan", "123")
        (self.folder/"attempts.jsonl").write_text("later primary data")
        self.assertEqual(reduced.run("report", "123"), self.before)
        self.execute.assert_not_called()
        self.inventory.assert_not_called()
        self.monitor.assert_not_called()
        self.probe.assert_not_called()

    def test_any_success_counts_once_and_skips_do_not_cover(self):
        config, groups, _, _ = reduced.load(self.output)
        first = groups[0]
        a, b = first["trials"]
        skipped = dict(skipped=True, error="blocked")
        groups = [dict(first, trials={a: skipped, b: skipped}),
                  dict(first, trials={a: first["trials"][a], b: skipped})]
        targets = reduced.design(config, self.state, groups)["targets"]
        self.assertEqual(len(targets), 7)
        self.assertEqual([t["candidate"] for t in targets if t["reason"] == "gap"], [b])

    def test_bounded_batches_and_no_duplicate_launch(self):
        self.assertEqual(reduced.run("collect", "123", 2)["pending"], 4)
        result = reduced.run("collect", "123", 16)
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(result["supplementary"]["success"], 6)
        self.assertEqual(result["original"]["success"], 2)
        with self.assertRaisesRegex(ValueError, "No pending"):
            reduced.run("collect", "123", 1)
        self.assertEqual(self.execute.call_count, 6)
        for name, digest in self.state["files"].items():
            self.assertEqual(cp.digest(self.folder/name), digest)

    def test_pause_after_current_target(self):
        def stopping(*args, **kwargs):
            reduced.run("pause", "123")
            return fake(*args, **kwargs)
        self.execute.side_effect = stopping
        self.assertEqual(reduced.run("collect", "123", 5)["pending"], 5)
        self.assertFalse((self.output/"pause.request").exists())
        self.assertFalse((self.output/"running.lock").exists())

    def test_mutual_exclusion_and_invalid_batch(self):
        for limit in (None, 0, 17):
            with self.assertRaises(ValueError):
                reduced.run("collect", "123", limit)
        (self.output/"running.lock").touch()
        with self.assertRaisesRegex(ValueError, "C12.7f"):
            cp.run("resume", "123")
        (self.output/"running.lock").unlink()
        (self.checkpoint/"running.lock").touch()
        with self.assertRaisesRegex(ValueError, "Primary"):
            reduced.run("collect", "123", 1)
        self.execute.assert_not_called()

    def test_defer_before_worker_and_preserve_failure(self):
        self.probe.return_value = dict(HW, free_mb=1)
        self.assertEqual(reduced.run("collect", "123", 2)["pending"], 6)
        self.execute.assert_not_called()
        self.probe.return_value = HW
        self.execute.side_effect = core.WorkerFailure("fixture")
        partial = reduced.run("collect", "123", 2)
        self.assertEqual(len(partial["unresolved"]), 1)
        self.assertEqual(partial["pending"], 5)
        self.execute.side_effect = fake
        final = reduced.run("collect", "123", 16)
        self.assertEqual(final["pending"], 0)
        self.assertFalse(final["coverage_complete"])
        self.assertEqual(final["covered"], 7)
        self.assertEqual(self.execute.call_count, 6)

    def test_corrupt_plan_or_result_rejected(self):
        path = self.output/"plan.json"
        original = path.read_bytes()
        path.write_text("{}")
        with self.assertRaisesRegex(ValueError, "plan"):
            reduced.run("collect", "123", 1)
        path.write_bytes(original)
        reduced.run("collect", "123", 1)
        (self.output/"results"/"0000.json").unlink()
        with self.assertRaisesRegex(ValueError, "Results"):
            reduced.run("collect", "123", 1)
        self.assertEqual(self.execute.call_count, 1)

    def test_unconfirmed_launch_blocks_automatic_replay(self):
        self.execute.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            reduced.run("collect", "123", 1)
        with self.assertRaisesRegex(ValueError, "Interrupted"):
            reduced.run("collect", "123", 1)
        self.assertEqual(self.execute.call_count, 1)

    def test_repeatability_uses_first_two_complete_groups(self):
        def group(x, y):
            return dict(id="a", trials={"x": dict(quality=1, strict_quality=1, score=1, elapsed_s=x),
                                        "y": dict(quality=0, strict_quality=0, score=0, elapsed_s=y)})
        data = reduced.repeatability([group(1, 2), group(3, 2), group(1, 2)])
        self.assertEqual(data["matched"], 2)
        self.assertEqual(data["same_quality"], 2)
        self.assertEqual(data["same_best"], 1)
        self.assertEqual(data["same_fastest"], 0)
        self.assertEqual(data["median_abs_relative_latency_change"], 1)

    def test_cuda_telemetry_gate_and_device_identity(self):
        config, _, plan, _ = reduced.load(self.output)
        row = dict(config["rows"][0], target="cuda", id="q4@cuda")
        config["rows"] = [row]
        config["profiles"] = {"q4": dict(name="test", identity=row["identity"],
                                         runtime="test", vram_mb=1200)}
        self.probe.return_value = dict(HW, gpu=[dict(index=0, name="test", free_mb=4000,
                                                     utilization_pct=10)])
        plan["targets"] = [dict(plan["targets"][0], candidate=row["id"], device="cuda")]
        monitor = Mock(reason="No NVML")
        with self.assertRaisesRegex(ValueError, "NVML"):
            reduced.collect(self.output, config, plan, 0, 1, monitor)
        self.execute.assert_not_called()
        monitor.reason = None
        monitor.samples = 1
        monitor.report.return_value = dict(vram_samples=3, vram_read_errors=0)
        # The fake returns a CPU generation, which must not count as CUDA.
        reduced.collect(self.output, config, plan, 0, 1, monitor)
        trial = cp.audit.read(self.output/"results"/"0000.json")["trial"]
        self.assertEqual(trial["requested_device"], "cuda")
        self.assertIn("error", trial)

    def test_mismatch_rejected_before_work(self):
        self.inventory.side_effect = ValueError("Model inventory changed")
        with self.assertRaisesRegex(ValueError, "inventory"):
            reduced.run("collect", "123", 2)
        self.execute.assert_not_called()
        self.assertEqual(self.before, reduced.run("report", "123"))
