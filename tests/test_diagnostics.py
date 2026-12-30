import unittest
from unittest.mock import patch
from aqos import core
from aqos import diagnostics


class HardwareTests(unittest.TestCase):
    def test_parse_multiple_devices(self):
        devices = core.parse_devices("GPU A, 8192, 4010, 70\nGPU B, 4096, 2400, 3")
        self.assertEqual(devices[0]["free_mb"], 4010)
        self.assertEqual(devices[1]["index"], 1)

    def test_unknown_is_not_free_memory(self):
        self.assertIsNone(core.parse_devices("GPU, 8000, N/A, 5"))
        self.assertIsNone(core.parse_devices("GPU, 8000, 9000, 5"))
        with patch("aqos.core.shutil.which",return_value=None):
            report = diagnostics.report()
            self.assertEqual(report["gpu_telemetry"], "unknown")
            self.assertIsNone(report["snapshot"]["gpu"])
            self.assertEqual(report["configured_backend"], "llama.cpp CPU")
