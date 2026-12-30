import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from aqos import artifacts
from aqos import core
from benchmarks import evaluation
from benchmarks import predictors
from benchmarks import study
from aqos import vram
from tests.test_core import generation, HW


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.hw = dict(HW,gpu=[dict(index=0,name="fixture",utilization_pct=10,
                                   total_mb=6144,free_mb=4500)])
        base = core.bank("config/bank.json")+artifacts.catalog()
        self.profiles = {}
        for r in base:
            r.update(ready=True,identity={"runtime":"cpu-v","variant":r["id"]})
            self.profiles[r["id"]] = dict(identity=r["identity"],name="fixture",
                                          runtime="gpu-v",vram_mb=1700)
        self.rows = study.candidates(base,study.DEFAULTS,["cpu","cuda"],self.profiles)
        self.cases = evaluation.cases()
        self.a = core.analyze("Calculate 2+2")

    def test_expanded_inventory(self):
        base = core.bank("config/bank.json") + artifacts.catalog()
        rows = study.candidates(base, study.EXPANDED, ["cpu", "cuda"], self.profiles)
        self.assertEqual(len(self.rows), 10)
        self.assertEqual(len({r["id"] for r in rows}), 16)
        self.assertEqual(len({r["model_id"] for r in rows}), 4)
        self.assertEqual({r["parameters_b"] for r in rows}, {.36, .5, 1.5, 1.7})
        for r in rows:
            self.assertEqual(r["family_vocab"], ["Qwen2.5", "SmolLM2"])
            self.assertIn(r["feature_family"], r["family_vocab"])
        self.assertEqual(study.artifact(rows[0])["family"], base[0]["family"])
        with self.assertRaisesRegex(ValueError, "Not installed"):
            study.candidates(base[:-1], study.EXPANDED, ["cpu"], self.profiles)

    def test_full_fixture(self):
        def fake(row, a, gpu_python, sample):
            device = "cuda" if gpu_python else "cpu"
            return dict(generation(row,"Paris"),device=device,
                        runtime_version="gpu-v" if gpu_python else "cpu-v",
                        peak_mb=row["ram_mb"],elapsed_s=1 if gpu_python else 2,
                        first_s=.2,content_tokens=10,tokens_s=8)
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            folder = Path(root)
            monitor = Mock()
            monitor.report.return_value = dict(vram_samples=2, vram_warning=None)
            study.collect(self.rows,self.cases,3,folder,self.profiles,monitor,
                          lambda:self.hw,fake)
            lines = (folder/"attempts.jsonl").read_text().splitlines()
            groups = [json.loads(s) for s in (folder/"trials.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines),900)
        self.assertEqual(len(groups),90)
        self.assertNotIn("Paris",lines[0])
        summary = study.report(groups,self.rows)
        self.assertEqual(len(summary),10)
        self.assertTrue(all(s["success"]==90 for s in summary.values()))
        self.assertEqual(summary["q4@cuda"]["elapsed_s"]["median"],1)
        self.assertEqual(summary["q4@cpu"]["elapsed_s"]["median"],2)
        self.assertNotEqual(predictors.vector(groups[0],self.rows[0]),
                            predictors.vector(groups[0],self.rows[1]))
        self.assertNotEqual(predictors.vector(groups[0],self.rows[4]),
                            predictors.vector(groups[0],self.rows[6]))
        from benchmarks import bundle
        config = dict(schema=study.SCHEMA, rows=self.rows, profiles=self.profiles,
                      cases=self.cases, repeats=3, case_hash="fixture")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = predictors.evaluate(groups,self.rows,export_config=config,root=root)
            key = result["bundle_id"]
            self.assertEqual(bundle.load(root,key)["schema"],study.SCHEMA)
            self.assertEqual(result["eligible_profiles"],[])
            (root/(key+".json")).write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed"):
                bundle.load(root,key)
            with self.assertRaises(ValueError):
                bundle.load(root,"../bad")
        from benchmarks import compare, comparison_report
        config["dataset"] = "pilot"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"inputs.json").write_text(json.dumps(config))
            (folder/"trials.jsonl").write_text(chr(10).join(map(json.dumps,groups)))
            report = comparison_report.run(folder,draws=100)
            self.assertTrue((folder/"comparison.md").exists())
            self.assertEqual(json.loads((folder/"comparison.json").read_text())["audit"],{"success":900})
            self.assertEqual(report["validation_slots"],21)
            self.assertEqual(report["policies"]["tree/resource_only"]["n"],21)
            self.assertEqual(report["policies"]["tree/prompt_only"]["n"],21)
            self.assertEqual(report["policies"]["heuristic"]["paired"]["score"]["groups"],7)
            self.assertEqual(report["policies"]["fixed/q4@cpu"]["elapsed_s"]["p95"],2)
            self.assertEqual(report["policies"]["adaptive_balanced"]["score"],
                             result["policies"]["adaptive_balanced"]["score"])
            self.assertNotIn("Paris",(folder/"comparison.json").read_text())
        with self.assertRaisesRegex(ValueError,"duplicated"):
            compare.validate(config,groups[:-1]+[groups[0]])
        with self.assertRaisesRegex(ValueError,"split"):
            compare.validate(config,[dict(groups[0],split="test")]+groups[1:])
        with self.assertRaisesRegex(ValueError,"admission"):
            compare.validate(config,[dict(groups[0],heuristic=[])]+groups[1:])
        with self.assertRaisesRegex(ValueError,"identity"):
            bad = dict(groups[0]["trials"])
            bad["q4@cpu"] = dict(bad["q4@cpu"],executed_digest="wrong")
            compare.validate(config,[dict(groups[0],trials=bad)]+groups[1:])
        self.assertEqual(result["validation_groups"],21)
        self.assertEqual(result["training_groups"],69)
        self.assertNotIn("content_tokens",result["feature_names"])
        self.assertIn("cuda",result["feature_names"])

    def test_cuda_cannot_substitute_cpu(self):
        row = self.rows[1]
        run = Mock(return_value=dict(generation(study.artifact(row)),device="cpu",runtime_version="cpu-v"))
        t = study.attempt(row,self.a,self.cases[0],self.hw,self.profiles,vram.Monitor(),run)
        self.assertIn("mismatch",t["error"])
        run.assert_called_once()
        self.assertEqual(t["score"],-1)

    def test_pressure_blocks_launch(self):
        for hw in (dict(self.hw,free_mb=600),dict(self.hw,gpu=None),
                   dict(self.hw,gpu=[dict(self.hw["gpu"][0],free_mb=1800)])):
            run = Mock()
            t = study.attempt(self.rows[1],self.a,self.cases[0],hw,self.profiles,vram.Monitor(),run)
            self.assertTrue(t["skipped"])
            run.assert_not_called()

    def test_grade_and_stop_summary(self):
        row = self.rows[0]
        case = next(c for c in self.cases if c["id"]=="math-3")
        groups = []
        for flag in (True, False, None):
            result = dict(generation(study.artifact(row),"15 percent of 240 is 36"),
                          device="cpu",runtime_version="cpu-v",peak_mb=500,elapsed_s=1,
                          first_s=.2,content_tokens=10,tokens_s=5,truncated=flag)
            trial = study.attempt(row,self.a,case,self.hw,self.profiles,vram.Monitor(),
                                  Mock(return_value=result))
            self.assertNotIn("answer",trial)
            self.assertEqual(trial["strict_quality"],0)
            self.assertEqual(trial["quality"],0 if flag else 1)
            groups.append({"trials":{row["id"]:trial}})
        stats = study.report(groups,[row])[row["id"]]
        self.assertEqual((stats["truncated"],stats["unknown_finish"],stats["wrapped_matches"]),(1,1,2))

    def test_invalid_inventory(self):
        with self.assertRaisesRegex(ValueError,"Not installed: missing"):
            study.candidates([],["missing"],["cpu"],{})
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            study.candidates([],["q4","q4"],["cpu"],{})

    def test_launch_features_are_separate(self):
        g = dict(hardware=self.hw,x=core.features(self.a,self.hw),
                 signals=self.a["signals"],cap=None)
        row = self.rows[1]
        launch = dict(self.hw,free_mb=3100,cpu_pct=77)
        names = predictors.feature_names(row)
        x = dict(zip(names,predictors.vector(g,row,launch)))
        self.assertEqual(x["available_mb"],3100-core.HOST_RESERVE_MB)
        self.assertEqual(x["cpu_pct"],77)
        self.assertEqual(x["gpu_free_mb"],4500)
        self.assertEqual(x["cuda"],1)
        self.assertEqual(x["family=Qwen2.5"], 1)
        legacy = dict(row, family_vocab=[row["family"], "SmolLM2"])
        del legacy["feature_family"]
        old = dict(zip(predictors.feature_names(legacy), predictors.vector(g, legacy)))
        self.assertEqual(old["family=Qwen2.5-0.5B-Instruct"], 1)
        self.assertEqual(g["x"][-1],self.hw["cpu_pct"])

    def test_metric_scopes(self):
        monitor = vram.Monitor()
        monitor.api = Mock()
        monitor.handle = 0
        monitor.reason = None
        monitor.api.nvmlDeviceGetMemoryInfo.side_effect = [
            SimpleNamespace(used=mb*2**20,total=6144*2**20) for mb in [100,1400,800]]
        monitor.api.nvmlDeviceGetUtilizationRates.return_value.gpu = 75
        monitor.api.nvmlDeviceGetComputeRunningProcesses.return_value = [
            SimpleNamespace(pid=123,usedGpuMemory=500*2**20),
            SimpleNamespace(pid=321,usedGpuMemory=None),
            SimpleNamespace(pid=222,usedGpuMemory=2**64-1)]
        for _ in range(3):
            monitor.sample()
        report = monitor.report(123)
        self.assertEqual(report["gpu_delta_mb"],1300)
        self.assertEqual(report["gpu_peak_used_mb"],1400)
        self.assertEqual(report["worker_vram_peak_mb"],500)
        for pid in (321,222,999):
            self.assertIsNone(monitor.report(pid)["worker_vram_peak_mb"])
        monitor.reset()
        self.assertIsNone(monitor.report(123)["gpu_delta_mb"])
