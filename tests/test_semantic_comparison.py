from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks import semantic_comparison as comparison


def judgment(**extra):
    return dict(dict(item="opaque", expected="9", asserted="9", conclusion="clear",
                     format_followed=True, explanation_issue=False), **extra)


class SemanticComparisonTests(unittest.TestCase):
    def test_review_values(self):
        self.assertTrue(comparison.same_value("math", "−5.00", "-5"))
        self.assertFalse(comparison.same_value("context", "12", "00012"))
        self.assertFalse(comparison.same_value("code", "06", "6"))
        self.assertFalse(comparison.same_value("reasoning", "8:30", "08:30"))
        self.assertEqual(comparison.verdict({}, judgment(conclusion="unresolved", asserted=None)),
                         "unresolved")

    def test_explanation_split_preserved(self):
        a = {0: judgment()}
        b = {0: judgment(explanation_issue=True)}
        label, = comparison.resolve(a, b)
        self.assertFalse(label["explanation_a"])
        self.assertTrue(label["explanation_b"])
        for change in (dict(asserted="8"), dict(conclusion="unresolved", asserted=None),
                       dict(format_followed=False)):
            with self.assertRaisesRegex(ValueError, "adjudication"):
                comparison.resolve(a, {0: judgment(**change)})

    def test_block_disputed_key_or_shared_ids(self):
        cases = [dict(task="math", id="case", references=["9"])]
        for other, message in ((judgment(), "different IDs"),
                               (judgment(item="another", expected="8"), "Disputed key")):
            with patch.object(comparison, "load_panel", side_effect=[{0: judgment()}, {0: other}]):
                with self.assertRaisesRegex(ValueError, message):
                    comparison.panel_labels(None, [{}], cases)

    def test_changed_evidence(self):
        with TemporaryDirectory() as folder:
            f = Path(folder) / "packet.json"
            f.write_text("{}", encoding="utf8")
            original = comparison.collection.sha(f)
            self.assertEqual(comparison.checked_json(f, original), {})
            f.write_text("[]", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Changed review"):
                comparison.checked_json(f, original)

    def test_decisions_and_abstentions(self):
        def row(review, predicted):
            return dict(review=review, verdict=predicted, strict=False, credited=False, bare_format=False,
                        format_followed=False, explanation_a=False, explanation_b=False)
        report = comparison.stats([row("correct", "correct"), row("wrong", "correct"),
                                   row("unresolved", "wrong"), row("correct", "abstain")])
        self.assertEqual(report["false_accepts"], 1)
        self.assertEqual(report["false_rejects"], 0)
        self.assertEqual(report["unresolved_decided"], 1)
        self.assertEqual(report["missed_by_abstention"], 1)
        self.assertEqual((report["precision"], report["recall"], report["coverage"]), (0.5, 0.5, 0.75))

    def test_pairing(self):
        rows = [dict(case=i, model=model, review="correct" if j == 0 else "wrong",
                     verdict="abstain", strict=False, credited=False, format_followed=True)
                for i in range(24) for j, model in enumerate(comparison.frozen.CANDIDATES)]
        pairs = comparison.paired(rows)
        self.assertEqual(pairs["counts"]["review"]["first_only"], 24)
        self.assertEqual(pairs["counts"]["verdict"]["neither"], 24)
        with self.assertRaises(ValueError):
            comparison.paired(rows[:-1])
