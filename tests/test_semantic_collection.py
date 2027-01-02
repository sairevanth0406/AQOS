import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks import semantic_collection as collection


class CollectionTests(unittest.TestCase):
    def test_trial_contract(self):
        slot = dict(case="example", candidate="sample@cuda")
        case = dict(prompt="Find the tag", history=[], context="example", limit=48)
        model = dict(artifact_id="sample", model_id="model", format="Q4_K_M", sha256="digest")
        trial = dict(device="cuda", executed_id="sample", executed_model_id="model",
                     executed_format="Q4_K_M", executed_digest="digest", runtime_version="version",
                     cpu_affinity=[10], n_threads=1, n_threads_batch=1, output_limit=48,
                     timing_condition="single-efficiency-core-10", history_tokens=0,
                     finish_reason="length", truncated=True, vram_samples=50,
                     vram_warning=None, vram_read_errors=0)
        record = dict(slot=slot, trial=trial, input=case, answer="Unscored sample")

        def check(r):
            collection.check_trial(r, slot, case, model, "version")

        check(record)
        for change in (dict(n_threads_batch=2), dict(cpu_affinity=[3]), dict(quality=0),
                       dict(vram_read_errors=1), dict(truncated=False), dict(executed_digest="changed"),
                       dict(device="cpu"), dict(history_tokens=5), dict(output_limit=49)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check(dict(record, trial=dict(trial, **change)))
        for change in (dict(answer="  "), dict(input=dict(case, references=["key"])),
                       dict(slot=dict(slot, case="other"))):
            with self.assertRaises(ValueError):
                check(dict(record, **change))

    def test_six_batches_and_fresh_samples(self):
        lines = [f"2027-01-02T12:00:0{i},diagnostic-{i},61.1,{50+i},ready\n" for i in range(1, 7)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "temperatures.csv"
            path.write_text("".join(lines), encoding="utf8")
            trace = collection.trace(path)
            self.assertEqual(trace["all"]["gpu_max_c"], 56)
            self.assertEqual(trace["duration_s"], 5)
            for bad in (lines[:-1], lines[::-1], lines + ["2027-01-02T12:00:09,cooldown,60,55,ready\n"]):
                path.write_text("".join(bad), encoding="utf8")
                with self.assertRaises(ValueError):
                    collection.trace(path)

    def test_active_or_unconfirmed_blocks_final_audit(self):
        for name in ("running.lock", "inflight.json"):
            with TemporaryDirectory() as folder:
                path = Path(folder)
                (path / name).write_text(json.dumps({}), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "active"):
                    collection.audit(path, path)
