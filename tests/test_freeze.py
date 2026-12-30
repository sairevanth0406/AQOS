"""Public regression tests never open the private holdout."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from benchmarks import evaluation
from benchmarks import holdout_check
from benchmarks import study


class FreezeTests(unittest.TestCase):
    def setUp(self):
        self.lock = json.loads(Path("data/development_lock.json").read_text(encoding="utf8"))
        self.dev = evaluation.cases("data/candidate_cases.json")
        self.scorer = Path(evaluation.__file__).read_text(encoding="utf8")

    def test_development_lock(self):
        study.verify_development(self.dev, self.lock, self.scorer)
        for change in (dict(limit=1), dict(split="test"), dict(references=["changed"]),
                       dict(prompt="changed"), dict(group_id="changed")):
            cases = [dict(self.dev[0], **change)] + self.dev[1:]
            with self.assertRaises(ValueError):
                study.verify_development(cases, self.lock, self.scorer)
        with self.assertRaises(ValueError):
            study.verify_development(self.dev, self.lock, self.scorer + "# drift")

    def test_private_checks_with_synthetic_cases(self):
        rows = [dict(r, split="test") for r in self.dev if r["split"] == "validation"]
        report = holdout_check.check(rows, [], self.lock)
        self.assertEqual((report["cases"], report["groups"]), (28, 14))
        for change in (dict(split="train"), dict(limit=1), dict(references=[]),
                       dict(id=rows[1]["id"]), dict(group_id="unpaired")):
            with self.assertRaises(ValueError):
                holdout_check.check([dict(rows[0], **change)] + rows[1:], [], self.lock)
        public = dict(rows[0], id="public", group_id="public")
        with self.assertRaises(ValueError):
            holdout_check.check(rows, [public], self.lock)
        altered = deepcopy(rows)
        altered[0]["references"] = ["new"]
        self.assertNotEqual(report["sha256"], holdout_check.check(altered, [], self.lock)["sha256"])
