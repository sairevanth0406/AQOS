import unittest
from unittest.mock import patch

from benchmarks import pressure
from tests.test_core import HW


class PressureTests(unittest.TestCase):
    def test_no_load_without_headroom(self):
        row = dict(id="q4@cpu", target="cpu", ram_mb=1000)
        case = dict(prompt="hi", context="", limit=8, difficulty=1, id="a")
        with patch.object(pressure, "load") as load:
            result = pressure.probe("ram", row, case, {}, None, lambda:dict(HW,free_mb=1550))
            self.assertTrue(result["skipped"])
            load.assert_not_called()

    def test_bands(self):
        for pct in (0,19,20,79,80,100):
            hw = dict(gpu=[dict(utilization_pct=pct)])
            row = dict(target="cuda")
            self.assertEqual(pressure.check("gpu",row,hw) is None,20<=pct<80)
            self.assertEqual(pressure.check("baseline",row,hw) is None,pct<20)

    def test_cleanup_on_failure(self):
        with patch.object(pressure,"Process") as process, patch.object(pressure,"Event") as event:
            process.return_value.is_alive.return_value = False
            with self.assertRaises(ValueError):
                with pressure.load("cpu"):
                    raise ValueError()
            event.return_value.set.assert_called_once()
            process.return_value.join.assert_called_once()
