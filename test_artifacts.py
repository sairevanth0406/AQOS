import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import artifacts


class Artifacts(unittest.TestCase):
    def test_pins(self):
        for row in json.loads(Path("bank.json").read_text()):
            url,digest,_ = artifacts.source(row["id"])
            self.assertIn(artifacts.REVISION,url)
            self.assertEqual(row["sha256"],digest)
            self.assertEqual(len(bytes.fromhex(digest)),32)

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
