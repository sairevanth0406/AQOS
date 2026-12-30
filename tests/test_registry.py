import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aqos import core
from aqos import registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.local = self.root/"local"
        self.extra = self.local/"registry.d"
        self.extra.mkdir(parents=True)
        self.models = self.root/"models"
        self.models.mkdir()
        self.variant = dict(id="fixture-2b-q4", model_id="fixture-2b", family="Fixture",
                            parameters_b=2, bits=4, format="Q4_K_M", context=4096,
                            ram_mb=2000, revision="test-1", sha256="a"*64,
                            file=str(self.models/"fixture.gguf"))

    def write(self, *rows):
        (self.extra/"fixtures.json").write_text(json.dumps(rows))

    def load(self):
        return registry.load(extensions=self.extra, root=self.models)

    def test_multiple_models_and_formats(self):
        another = dict(self.variant, id="fixture-2b-q5", bits=5, format="Q5_K_M",
                       file=str(self.models/"second.gguf"), sha256="b"*64)
        self.write(self.variant, another)
        rows = self.load()
        self.assertEqual(len(rows), 5)
        self.assertEqual(len({r["model_id"] for r in rows}), 2)
        self.assertEqual(sum(r["bits"] == 4 for r in rows), 2)
        self.write(another)
        self.assertEqual(len(self.load()), 4)

    def test_collisions_and_invalid_metadata(self):
        self.write(self.variant, self.variant)
        with self.assertRaises(ValueError):
            self.load()
        for change in (dict(id="q4"), dict(sha256="bad"), dict(bits=True),
                       dict(parameters_b=0), dict(context=1), dict(device="cuda"),
                       dict(file=str(self.root/"outside.gguf")), dict(model_id=registry.BASE),
                       dict(sha256=registry.load()[0]["sha256"])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.write(dict(self.variant, **change))
                self.load()

    def test_discovery_and_readiness(self):
        self.write(self.variant)
        unknown = self.models/"unknown.gguf"
        unknown.write_bytes(b"GGUF")
        self.assertEqual(registry.unregistered(self.load(), self.models), ["unknown.gguf"])
        with (
            patch("aqos.core.LOCAL", self.local),
            patch("aqos.core.runtime_version", return_value="fixture"),
            patch("aqos.core.registry.load", side_effect=self.loader()),
        ):
            self.assertEqual(core.bank()[-1]["state"], "missing")
            Path(self.variant["file"]).write_bytes(b"GGUF"+bytes(2048))
            row = core.bank()[-1]
            self.assertFalse(row["ready"])
            self.assertTrue(core.bank(preflight=True)[-1]["ready"])
            record = dict(identity=row["identity"], profile=core.PROFILE, peak_mb=1234)
            (self.local/"approved.json").write_text(json.dumps({row["id"]: record}))
            self.assertTrue(core.bank()[-1]["ready"])
            self.write(dict(self.variant, parameters_b=3))
            self.assertFalse(core.bank()[-1]["ready"])

    def loader(self):
        load = registry.load
        return lambda **kwargs: load(root=self.models, extensions=kwargs["extensions"])
