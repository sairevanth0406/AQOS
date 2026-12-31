import unittest
from unittest.mock import patch

from benchmarks import gpu_pressure, pressure
from tests.test_core import HW


class PressureTests(unittest.TestCase):
    def test_no_load_without_headroom(self):
        row = dict(id="q4@cpu", target="cpu", ram_mb=1000)
        case = dict(prompt="hi", context="", limit=8, difficulty=1, id="a")
        with patch.object(pressure, "load") as load:
            result = pressure.probe("ram", row, case, {}, None, lambda:dict(HW,free_mb=1550))
            self.assertTrue(result["skipped"])
            load.assert_not_called()

    def test_gpu_helper_guard(self):
        busy = dict(HW, gpu=[dict(utilization_pct=90)])
        with patch.object(gpu_pressure.devices, "profiles", return_value={}), \
                patch.object(gpu_pressure.core, "hardware", return_value=busy), \
                patch.object(gpu_pressure.mp, "Process") as process:
            with self.assertRaisesRegex(RuntimeError, "load band"):
                gpu_pressure.run()
            process.assert_not_called()

    def test_gpu_helper_stops_on_probe_error(self):
        idle = dict(HW, gpu=[dict(utilization_pct=0)])
        with patch.object(gpu_pressure.devices, "profiles", return_value={}), \
                patch.object(gpu_pressure.core, "hardware", return_value=idle), \
                patch.object(gpu_pressure.study, "reason", return_value=None), \
                patch.object(gpu_pressure.vram, "Monitor") as monitor, \
                patch.object(gpu_pressure.mp, "Process") as process, \
                patch.object(gpu_pressure.mp, "Event") as event, \
                patch.object(gpu_pressure.time, "sleep"), \
                patch.object(pressure, "probe", side_effect=RuntimeError("probe failed")):
            monitor.return_value.__enter__.return_value.reason = None
            process.return_value.is_alive.return_value = False
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                gpu_pressure.run()
            event.return_value.set.assert_called_once()
            process.return_value.join.assert_called_once()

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
