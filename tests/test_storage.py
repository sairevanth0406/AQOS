import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from aqos import storage


class Storage(unittest.TestCase):
    @patch.dict(os.environ, AQOS_MODEL_BUDGET_MIB="2", AQOS_DISK_RESERVE_MIB="1")
    def test_limits_and_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"nested"/"unknown.gguf"
            path.parent.mkdir()
            path.write_bytes(b"GGUF")
            disk = SimpleNamespace(total=10**8, free=10**8)
            with patch("aqos.storage.shutil.disk_usage", return_value=disk):
                capacity = 2*2**20-4
                storage.require_space(tmp, capacity)
                with self.assertRaises(OSError):
                    storage.require_space(tmp, capacity+1)
                disk.free = 2**20+100
                self.assertEqual(storage.snapshot(tmp)["available_bytes"], 100)
                disk.free = 0
                self.assertEqual(storage.snapshot(tmp)["available_bytes"], 0)
                self.assertEqual(path.read_bytes(), b"GGUF")

    def test_reject_before_network(self):
        from aqos import artifacts
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, AQOS_MODEL_BUDGET_MIB="0"):
            row = dict(id="q4", file=str(Path(tmp)/"q4.gguf"), sha256=artifacts.source("q4")[1])
            with self.assertRaises(OSError):
                artifacts.install(row, True, lambda *args, **kw: self.fail("network called"))
