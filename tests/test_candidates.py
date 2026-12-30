"""Dataset checks do not invoke any model or execute prompt text."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from benchmarks import evaluation
from benchmarks import study
from benchmarks import review_audit


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.path = Path("data/candidate_cases.json")
        self.rows = json.loads(self.path.read_text(encoding="utf8"))
        self.dev = evaluation.cases(self.path)

    def test_groups_and_split_isolation(self):
        self.assertEqual(len(self.rows),168)
        self.assertEqual(len(self.dev),140)
        self.assertEqual(Counter(r["split"] for r in self.rows),
                         {"train":112,"validation":28,"test":28})
        groups = Counter(r["group_id"] for r in self.rows)
        self.assertEqual(len(groups),84)
        self.assertEqual(set(groups.values()),{2})
        for task in evaluation.METRICS:
            self.assertEqual(Counter(r["split"] for r in self.rows if r["task"]==task),
                             {"train":16,"validation":4,"test":4})
        reserved = {r["group_id"] for r in self.rows if r["split"]=="test"}
        self.assertFalse(reserved.intersection(r["group_id"] for r in self.dev))
        self.assertFalse({r["id"] for r in self.rows}.intersection(r["id"] for r in evaluation.cases()))

    def test_review_record(self):
        review = json.loads(Path("data/candidate_review.json").read_text(encoding="utf8"))
        follow = json.loads(Path("data/candidate_followup.json").read_text(encoding="utf8"))
        self.assertEqual(review["revised_sha256_lf"], follow["parent_sha256_lf"])
        self.assertEqual(follow["sha256_lf"], review_audit.digest(self.path))
        self.assertEqual(follow["development"], review_audit.audit(self.dev, evaluation.cases()))
        self.assertEqual(follow["development"]["cross_split_template_pairs"], {})
        self.assertEqual(set(follow["review"]), {r["group_id"] for r in self.rows
                         if r["task"] == "context" or r["group_id"] == "c123-code-03"
                         or (r["split"] == "validation" and r["task"] in ("code", "translation", "summary"))})
        self.assertEqual(follow["audit"], review_audit.audit(self.rows, evaluation.cases()))
        self.assertEqual(set(review["groups"]), {r["group_id"] for r in self.rows})
        for row in self.rows:
            group = review["groups"][row["group_id"]]
            self.assertEqual(group["split"], row["split"])
            self.assertIn(group["decision"], {"accept", "revise", "flag"})
            self.assertTrue(group["rationale"])
            self.assertEqual(len(group["blind_strict_scores"]), 2)
            for ref in group["changes"].get(row["id"], {}).get("added", []):
                self.assertIn(ref, row["references"])
                if row["task"] == "summary":
                    self.assertLessEqual(len(ref.split()), 10)
        first = self.rows[0]
        with self.assertRaisesRegex(ValueError, "Split overlap"):
            review_audit.audit([first, dict(first, split="other")], [])

    def test_dialogue_and_context(self):
        analyses = [study.analyze_case(r) for r in self.dev]
        self.assertTrue(all(a["required"]<=4096 for a in analyses))
        self.assertEqual(sum(a["signals"]["history_turns"]==2 for a in analyses),30)
        self.assertEqual(sum(a["context_bytes"]>=2000 for a in analyses),10)
        self.assertEqual(sum(bool(r["history"]) for r in self.rows),36)
    def test_lookup_positions_and_keys(self):
        import re
        positions = {}
        suffixes = {}
        for r in self.rows:
            if r["task"] != "context":
                continue
            target, = re.findall(r"[A-Z]+-[0-9]{2}", r["prompt"])
            lines = r["context"].splitlines()
            ids = [re.search(r"[A-Z]+-[0-9]{2}", line)[0] for line in lines]
            self.assertEqual(len(ids), len(set(ids)))
            index = ids.index(target)
            self.assertEqual(re.findall(r"[0-9]{5}", lines[index]), r["references"])
            split = r["split"]
            suffixes.setdefault(split, set()).add(target[-2:])
            positions.setdefault((split, len(ids) == 62), []).append(index / (len(ids)-1))
        for split in ("train", "validation", "test"):
            self.assertGreaterEqual(len(suffixes[split]), 2)
            for long in (True, False):
                ratios = positions[split, long]
                self.assertLess(min(ratios), 1/3)
                self.assertGreater(max(ratios), 2/3)
        for split in ("validation", "test"):
            self.assertLessEqual(suffixes[split], suffixes["train"])

    def test_review_keys(self):
        # Literal expected outputs, independent of any execution of benchmark code.
        for task,expected in [
            ("math","72 224 -47 61 112 351 24 18 28 42 90 204 9 -3 21 39 197 586 52 110 7 11 75 56"),
            ("code","nri ing -5 3 3 4 20 18 CAT aPPLE a-b-c ksed 2 1 14 20 3 4 9 3 18 9 2 2")]:
            self.assertEqual([r["references"][0] for r in self.rows if r["task"]==task],expected.split())
        for row in self.rows:
            for answer in row["references"]:
                self.assertAlmostEqual(evaluation.score(row,answer),1.)

    def test_malformed_dialogue_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"candidate.json"
            for history in ([{"role":"user","content":"hello"}],
                            [{"role":"system","content":"hello"}]*2, None):
                self.rows[0]["history"]=history
                path.write_text(json.dumps(self.rows))
                with self.assertRaisesRegex(ValueError,"Invalid dialogue"):
                    evaluation.cases(path)
            self.rows[0]["history"]=[]
            self.rows.append(dict(self.rows[0],id="copy"))
            path.write_text(json.dumps(self.rows))
            with self.assertRaises(ValueError):
                evaluation.cases(path)
