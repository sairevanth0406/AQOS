"""Metadata-only GGUF registry. Discovery never downloads or approves weights."""
import json
from pathlib import Path
import re

from aqos.artifacts import REVISION, source, catalog

BASE = "qwen2.5-0.5b-instruct"
PINS = {"f16": ("F16", 16), "q8": ("Q8_0", 8), "q4": ("Q4_K_M", 4)}
KEY = re.compile(r"[a-z0-9][a-z0-9._-]{0,127}")


def validate(row):
    if not isinstance(row, dict):
        raise ValueError("Expected a variant object")
    for k in ("id", "model_id", "family", "file", "sha256", "revision", "format"):
        if not isinstance(row.get(k), str) or not row[k].strip():
            raise ValueError(f"Missing or invalid {k}")
    key = row["id"]
    if not KEY.fullmatch(key) or not KEY.fullmatch(row["model_id"]):
        raise ValueError("Invalid variant or model ID")
    if not re.fullmatch("[0-9a-f]{64}", row["sha256"]):
        raise ValueError("Expected a lowercase SHA-256 digest")
    if any(k in row for k in ("ready", "identity", "state")):
        raise ValueError("Runtime approval fields cannot be declared in a manifest")
    if Path(row["file"]).suffix.lower() != ".gguf":
        raise ValueError("Expected a GGUF file")
    for k, minimum in (("bits", 1), ("context", 128), ("ram_mb", 1)):
        if type(row.get(k)) is not int or row[k] < minimum:
            raise ValueError(f"Invalid {k}")
    size = row.get("parameters_b")
    if type(size) not in (int, float) or not 0 < size < 1e9 or row["bits"] > 32:
        raise ValueError("Invalid parameter size or precision")
    if row.get("device", "cpu") != "cpu" or row.get("vram_mb", 0):
        raise ValueError("Only CPU profiles are supported by this worker")
    pin = next((r for r in catalog() if r["id"] == key), None)
    if pin and (type(pin.get("size_bytes")) is not int or pin["size_bytes"] <= 0):
        raise ValueError("Invalid catalog size")
    if pin and row != pin:
        raise ValueError("Configuration differs from catalog")
    if key in PINS and (
        (row["format"], row["bits"]) != PINS[key]
        or row["sha256"] != source(key)[1] or row["revision"] != REVISION
        or row["family"] != "Qwen2.5-0.5B-Instruct"
        or row["model_id"] != BASE or size != 0.5
    ):
        raise ValueError("Configuration does not match the pinned CPU pilot")


def load(path="config/bank.json", extensions=None, root="models", *, include_installed=False):
    """Combine the base bank and sorted local JSON arrays without caching."""
    files = [Path(path)]
    if extensions is not None:
        files.extend(sorted(Path(extensions).glob("*.json")))
    rows, models = [], {}
    ids, paths, digests = set(), set(), set()
    batches = [(f, json.loads(f.read_text(encoding="utf8"))) for f in files]
    if include_installed:
        installed = [r for r in catalog() if Path(r["file"]).is_file()]
        if installed:
            batches.append((Path("config/catalog.json"), installed))
    for manifest, entries in batches:
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"{manifest.name}: expected a nonempty array")
        for entry in entries:
            try:
                validate(entry)
                key, model = entry["id"], entry["model_id"]
                file = Path(entry["file"]).resolve()
                if manifest != files[0] and not file.is_relative_to(Path(root).resolve()):
                    raise ValueError("Local weights must be inside models/")
                if key in ids or file in paths or entry["sha256"] in digests:
                    raise ValueError(f"Duplicate variant ID, file or digest for {key}")
                metadata = (entry["family"], entry["parameters_b"])
                if models.setdefault(model, metadata) != metadata:
                    raise ValueError(f"Inconsistent family or size for {model}")
                ids.add(key)
                paths.add(file)
                digests.add(entry["sha256"])
                rows.append(entry)
            except ValueError as exc:
                raise ValueError(f"{manifest.name}: {exc}") from exc
    return rows


def unregistered(rows, root="models"):
    known = {Path(row["file"]).resolve() for row in rows}
    folder = Path(root)
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*")
                  if p.suffix.lower() == ".gguf" and p.is_file()
                  and p.resolve().is_relative_to(folder.resolve()) and p.resolve() not in known)


if __name__ == "__main__":
    from aqos import core
    bank = core.bank()
    for row in bank:
        print(row["model_id"], row["id"], row["format"], row["state"])
    for name in unregistered(bank):
        print("unregistered", name)
