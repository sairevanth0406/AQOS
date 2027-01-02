import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmarks import evaluation, response_diagnostic as diagnostic, response_report as report


class ResponseDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = evaluation.cases(Path("data/candidate_cases.json"))
        cls.slots = diagnostic.design(cls.cases)
        cls.probes = {slot["probe"]["id"]: slot["probe"] for slot in cls.slots}

    def test_plan(self):
        self.assertEqual(self.slots, diagnostic.design(self.cases))
        train = {c["id"]: c for c in self.cases if c["split"] == "train"}
        self.assertEqual(len(self.slots), 40)
        self.assertEqual(len(self.probes), 20)
        for i in range(0, 40, 2):
            a, b = self.slots[i:i+2]
            self.assertEqual({a["candidate"], b["candidate"]}, set(diagnostic.CANDIDATES))
            self.assertEqual(a["probe"], b["probe"])
            probe = a["probe"]
            source = train[probe["source"]]
            for key in ("task", "split", "references", "limit"):
                self.assertEqual(probe[key], source[key])
        with self.assertRaises(KeyError):
            diagnostic.design([dict(c, split="validation") if c["id"] == "c123-code-03-a" else c
                               for c in self.cases])

    def test_equivalent_turns(self):
        for probe in self.probes.values():
            if probe["history"]:
                direct = self.probes[probe["id"].removesuffix("-history") + "-direct"]
                premise, ack = probe["history"]
                self.assertEqual(ack, {"role": "assistant", "content": "Understood."})
                self.assertEqual(direct["prompt"], premise["content"] + " " + probe["prompt"])
                self.assertEqual(direct["history"], [])
        self.assertTrue(self.probes["code-08-expression-direct"]["prompt"].startswith("Python 3: 2+3*4 "))
        self.assertTrue(self.probes["code-08-print-direct"]["prompt"].startswith("Python 3: print(2+3*4) "))

    def test_lookup_pairs(self):
        for position in (1, 3):
            for order in ("id-first", "tag-first"):
                short, long = [self.probes[f"context-{n}-{position}-{order}"]["context"].splitlines()
                               for n in (3, 62)]
                self.assertEqual(long[:3], short)
                self.assertEqual(len(long), 62)
                self.assertEqual(sum("PARCEL-17" in row for row in long), 1)
                row = long[position - 1].split(" | ")
                expected = ("PARCEL-17", "tag 16863")
                self.assertEqual((row[0], row[2]), expected if order == "id-first" else expected[::-1])

    @patch("benchmarks.response_diagnostic.compare.validate_trial")
    def test_replay_checks_worker_and_answer(self, validate):
        case = self.probes["math-direct"]
        slot = dict(probe=case, candidate=diagnostic.CANDIDATES[0])
        config = dict(rows=[{"id": slot["candidate"]}])
        trial = dict(cpu_affinity=[10], n_threads=1, n_threads_batch=1,
                     timing_condition="single-efficiency-core-10", vram_samples=10,
                     vram_warning=None, vram_read_errors=0, output_limit=case["limit"],
                     finish_reason="stop", truncated=False, history_tokens=0,
                     **evaluation.assess(case, "28"))
        record = dict(slot=slot, trial=trial, answer="28")
        self.assertEqual(diagnostic.verify(config, slot, record)["quality"], 1)
        validate.assert_called_once()
        for change in (dict(cpu_affinity=[0]), dict(n_threads=2), dict(vram_read_errors=1),
                       dict(history_tokens=1), dict(truncated=True), dict(output_limit=2)):
            with self.assertRaises(ValueError):
                diagnostic.verify(config, slot, dict(record, trial=dict(trial, **change)))
        with self.assertRaises(ValueError):
            diagnostic.verify(config, slot, dict(record, answer="28 or 27"))

    def test_separate_content_and_credit(self):
        first = dict(model="model", source="problem", task="code", factors=dict(turn="direct"),
                     credited=True, correct=True)
        second = dict(first, factors=dict(turn="history"), credited=False)
        pair = report.contrast([first, second], "turn", "direct", "history")
        self.assertEqual(pair["credited"]["first_only"], 1)
        self.assertEqual(pair["correct"]["both"], 1)
        for invalid in ([first], [first, second, first], [first, dict(second, model="other")]):
            with self.assertRaises(ValueError):
                report.contrast(invalid, "turn", "direct", "history")

    def test_temperature_coverage(self):
        lines = [f"2027-01-02T12:00:0{i},diagnostic-{i},70,{60+i},ready\n" for i in range(1, 6)]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "temperatures.csv"
            path.write_text("".join(lines), encoding="utf8")
            trace = report.temperatures(path)
            self.assertEqual(trace["all"]["gpu_max_c"], 65)
            self.assertEqual(trace["max_gap_s"], 1)
            for bad in (lines[1:], lines[::-1], lines + ["2027-01-02T12:00:09,cooldown,60,55,ready\n"]):
                path.write_text("".join(bad), encoding="utf8")
                with self.assertRaises(ValueError):
                    report.temperatures(path)
