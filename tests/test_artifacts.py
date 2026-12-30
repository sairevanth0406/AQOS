import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from aqos import artifacts


class Artifacts(unittest.TestCase):
    def test_pins(self):
        for row in json.loads(Path("config/bank.json").read_text()):
            url,digest,_ = artifacts.source(row["id"])
            self.assertIn(artifacts.REVISION,url)
            self.assertEqual(row["sha256"],digest)
            self.assertEqual(len(bytes.fromhex(digest)),32)

    def test_catalog_discovery_requires_installed_file(self):
        from aqos import registry
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"new.gguf"
            row = dict(artifacts.catalog()[0], file=str(path))
            with patch("aqos.registry.catalog", return_value=[row]):
                self.assertEqual(len(registry.load(root=tmp, include_installed=True)), 3)
                path.touch()
                self.assertEqual(registry.load(root=tmp, include_installed=True)[-1], row)
                with self.assertRaises(ValueError):
                    registry.validate(dict(row, format="Q8_0"))

    def test_multiple_repositories(self):
        from aqos import registry
        entries = artifacts.catalog()
        self.assertGreaterEqual(len(entries), 2)
        for row in entries:
            registry.validate(row)
            url, digest, _ = artifacts.source(row["id"])
            self.assertIn(row["repository"]+"/resolve/"+row["revision"], url)
            self.assertEqual(digest, row["sha256"])
            with self.assertRaises(ValueError):
                artifacts.install(dict(row,revision="changed"))

    def test_truncated_catalog_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"tiny.gguf"
            row = dict(artifacts.catalog()[0], file=str(path), size_bytes=10)
            with patch("aqos.artifacts.catalog", return_value=[row]):
                with self.assertRaisesRegex(ValueError,"incorrect size"):
                    artifacts.install(row,True,lambda *a,**kw:io.BytesIO(b"GGUF"))
            self.assertFalse(path.exists())

    def test_opt_in_and_reject_invalid_download(self):
        data = b"GGUF"+bytes(2048)
        digest = hashlib.sha256(data).hexdigest()
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                artifacts.FILES,{"test":("fixture",digest,1)}):
            path = Path(folder)/"model.gguf"
            row = {"id":"test","file":str(path),"sha256":digest}
            with self.assertRaises(FileNotFoundError):
                artifacts.install(row,opener=lambda *a,**kw:self.fail("unexpected download"))
            with self.assertRaises(ValueError):
                artifacts.install(row,True,lambda *a,**kw:io.BytesIO(data+b"bad"))
            self.assertFalse(path.exists())
            messages = []
            response = io.BytesIO(data)
            response.headers = {"Content-Length":str(len(data))}
            artifacts.install(row,True,lambda *a,**kw:response,messages.append)
            self.assertIn("100.0%",messages[-2])
            self.assertIn("SHA-256",messages[-1])
            self.assertEqual(artifacts.install(row),"verified")
            path.write_bytes(b"GGUFother")
            with self.assertRaises(ValueError):
                artifacts.install(row,True)
            self.assertEqual(path.read_bytes(),b"GGUFother")
