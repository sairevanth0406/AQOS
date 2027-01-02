from collections import Counter
from copy import deepcopy
from datetime import datetime, timedelta
from fractions import Fraction
from math import gcd
from statistics import median
import unittest
from unittest.mock import patch

from benchmarks import semantic_validation as sv


def clock(start, minutes):
    return (datetime.strptime(start, "%H:%M") + timedelta(minutes=minutes)).strftime("%H:%M")


class SemanticValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = sv.read(sv.BANK)
        cls.by_id = {c["id"]: c for c in cls.bank}
        cls.limits = sv.read("data/development_lock.json")["limits"]

    def test_keys(self):
        # Reconstruct values independently of the scorer, never evaluating prompt code.
        code = [32 + 8 + 4 + 1, [5, 12, 19, 31][2], 6, len("oct"), 3 * 3 * 3 * 3, 26]
        math = [int(median([18, 2, 5, 11])), 7 * 3.5 / 2,
                float(Fraction(3, 8) + Fraction(1, 4)), 2 * 3 - 5 * 4,
                2 / (2 + 6), gcd(84, 126)]
        times = [clock("21:50", 330),
                 min(t for t in ("07:05", "07:22", "07:46", "08:01") if t > "07:22"),
                 clock("00:08", -13), max("08:40", "09:25", "09:10"),
                 datetime.strptime("12:04 AM", "%I:%M %p").strftime("%H:%M"),
                 clock("16:10", -12 - 25)]
        tables = [self.by_id[f"sv1-context-{i}"]["context"].splitlines() for i in range(1, 7)]
        wing, revision, alias, seats, matrix, volume = tables
        capacities = [(int(row.split()[2]), row.split()[0]) for row in volume[1:]]
        tags = [
            next(row.split()[-1] for row in wing if row.startswith("West | active")),
            max(revision, key=lambda row: int(row.split()[1])).split()[-1].rstrip("."),
            next(row.split()[-1].rstrip(".") for row in alias if row.startswith("Cedar holds")),
            next(row.split()[-1].rstrip(".") for row in seats
                 if int(row[6:8]) <= 24 <= int(row[9:11])),
            matrix[1].split(" | ")[matrix[0].split(" | ").index("Rack C")],
            max(pair for pair in capacities if pair[0] < 60)[1],
        ]
        for task, keys in dict(code=code, math=math, reasoning=times, context=tags).items():
            for i, key in enumerate(keys, 1):
                self.assertEqual(self.by_id[f"sv1-{task}-{i}"]["references"], [str(key)])

    def test_pairing_and_order(self):
        plan = sv.verify()
        self.assertEqual(len(plan), 48)
        self.assertEqual(len({(s["case"], s["candidate"]) for s in plan}), 48)
        for start in range(0, 48, 8):
            batch = plan[start:start+8]
            self.assertEqual([s["case"] for s in batch[::2]], [s["case"] for s in batch[1::2]])
            problems = [self.by_id[s["case"]] for s in batch[::2]]
            self.assertEqual({c["task"] for c in problems}, set(sv.TASKS))
            self.assertEqual(sum(bool(c["history"]) for c in problems), 2)
            self.assertEqual(Counter(s["candidate"] for s in batch[::2]),
                             dict.fromkeys(sv.CANDIDATES, 2))
        for task in sv.TASKS:
            first = [s["candidate"] for s in plan[::2] if self.by_id[s["case"]]["task"] == task]
            self.assertEqual(Counter(first), dict.fromkeys(sv.CANDIDATES, 3))

    def test_invalid_inputs(self):
        for change in (dict(split="validation"), dict(history=[]), dict(style="explain"),
                       dict(references=[]), dict(limit=10), dict(group_id=self.bank[0]["group_id"])):
            bank = deepcopy(self.bank)
            bank[1].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                sv.validate(bank, [], self.limits)
        prior = dict(self.bank[0], group_id="other")
        with self.assertRaisesRegex(ValueError, "Duplicate input"):
            sv.validate(self.bank, [prior], self.limits)

    def test_lock_drift(self):
        self.assertEqual(sv.digest("a\r\nb"), sv.digest("a\nb"))
        for file in sv.FILES:
            lock = sv.read(sv.LOCK)
            lock["sha256_lf"][file] = "0" * 64
            with patch.object(sv, "read", return_value=lock), self.assertRaises(ValueError):
                sv.verify()
        with patch.object(sv, "schedule", return_value=[]), self.assertRaisesRegex(ValueError, "plan"):
            sv.verify()
