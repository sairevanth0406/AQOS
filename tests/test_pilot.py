import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

from benchmarks import pilot


class PilotTests(unittest.TestCase):
    def test_identity(self):
        row = dict(model_id="test",id="q4",sha256="expected",format="Q4_K_M")
        metrics = dict(executed_model_id="test",executed_id="q4",executed_digest="expected",executed_format="Q4_K_M",
                       peak_mb=500,elapsed_s=2,first_s=1,tokens_s=3)
        record = dict(answer="4",initial_choice="q4",selected="q4",metrics=metrics)
        pilot.verify_response(record,row)
        for key in ("executed_model_id","executed_id","executed_digest","executed_format","peak_mb"):
            bad = dict(record,metrics={**metrics,key:None})
            with self.assertRaises(ValueError):
                pilot.verify_response(bad,row)
        with self.assertRaises(ValueError):
            pilot.verify_response(dict(record,selected="q8"),row)

    def test_stop_before_benchmark(self):
        args = SimpleNamespace(setup=False,download=False,benchmark=True)
        run = Mock(side_effect=[None,None,None,None,subprocess.TimeoutExpired("probe",900)])
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(pilot.run_pilot(args,Path(folder),run),1)
            state = json.loads((Path(folder)/"summary.json").read_text())
        self.assertEqual(state["stage"],"API identity checks")
        self.assertEqual(state["status"],"failed")
        self.assertEqual(run.call_count,5)
        self.assertNotIn("--download",run.call_args_list[1].args[0])

    def test_benchmark_only_after_probe(self):
        args = SimpleNamespace(setup=False,download=True,benchmark=True)
        run = Mock()
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(pilot.run_pilot(args,Path(folder),run),0)
        commands = [call.args[0] for call in run.call_args_list]
        self.assertIn("--download",commands[1])
        self.assertIn("--check-runtime",commands[2])
        self.assertIn("--probe",commands[4])
        self.assertIn("benchmarks.experiment",commands[5])
        self.assertIn("benchmarks.predictors",commands[6])
        self.assertEqual(commands[5][-1], commands[6][-1])
        self.assertNotIn("--promote",commands[5])
