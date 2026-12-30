"""Pinned, opt-in provisioning. The inference path never downloads weights."""
import argparse
import re
import hashlib
import json
import os
from pathlib import Path
from aqos import storage
import tempfile
import urllib.request

BASE_SIZES = {"f16": 1266425696, "q8": 675710816, "q4": 491400032}
SOURCE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF"
REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
# Published SHA-256 values from the publisher's GGUF file pages.
FILES = {
    "f16": ("fp16", "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc", 1270),
    "q8": ("q8_0", "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e", 676),
    "q4": ("q4_k_m", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", 491),
}


def catalog():
    return json.loads((Path(__file__).resolve().parents[1] / "config/catalog.json").read_text(encoding="utf8"))


def source(key):
    if key not in FILES:
        row = next((r for r in catalog() if r["id"] == key), None)
        if row is None:
            raise ValueError(f"No pinned download for {key}")
        repo, rev, filename = row["repository"], row["revision"], row["filename"]
        if (not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_.-]+", repo)
                or not re.fullmatch("[0-9a-f]{40}", rev)
                or not re.fullmatch(r"[a-zA-Z0-9_.-]+[.]gguf", filename)):
            raise ValueError("Invalid catalog source")
        return (f"https://huggingface.co/{repo}/resolve/{rev}/{filename}",
                row["sha256"], (row["size_bytes"]+999999)//10**6)

    suffix, digest, mb = FILES[key]
    name = "qwen2.5-0.5b-instruct-" + suffix + ".gguf"
    return f"{SOURCE}/resolve/{REVISION}/{name}", digest, mb


def checksum(path):
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(row, download=False, opener=urllib.request.urlopen, progress=None):
    path = Path(row["file"])
    url, digest, mb = source(row["id"])
    pin = next((r for r in catalog() if r["id"] == row["id"]), None)
    exact = pin["size_bytes"] if pin else BASE_SIZES.get(row["id"])
    if pin and any(row.get(k) != v for k, v in pin.items()):
        raise ValueError("Variant differs from catalog pin")
    if row.get("sha256") != digest:
        raise ValueError("Registry and source digest differ")
    if path.exists():
        if (exact and path.stat().st_size != exact) or checksum(path) != digest:
            raise ValueError("Existing file differs. Preserve it and choose a clean destination.")
        return "verified"
    if not download:
        raise FileNotFoundError(f"Missing {path} (about {mb} MB)")
    path.parent.mkdir(parents=True, exist_ok=True)
    root = Path("models") if path.resolve().is_relative_to(Path("models").resolve()) else path.parent
    limit = exact or (mb+50)*10**6
    storage.require_space(root, limit)
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage)/"download"
        if progress:
            progress(f"Connecting for {row['id']} (about {mb} MB)")
        with opener(url,timeout=60) as response, temp.open("xb") as target:
            length = getattr(response, "headers", {}).get("Content-Length", "")
            total = int(length) if length.isdigit() else 0
            next_update = 0
            while block := response.read(1024*1024):
                if target.tell()+len(block) > limit:
                    raise ValueError("Download larger than expected")
                target.write(block)
                size = target.tell()
                if progress and (size >= next_update or size == total):
                    percent = f" ({min(100,100*size/total):.1f}%)" if total else ""
                    progress(f"{row['id']} downloaded {size/1e6:.1f} MB{percent}")
                    next_update = size + 25*10**6
        if progress:
            progress(f"{row['id']} checking SHA-256")
        if exact and temp.stat().st_size != exact:
            raise ValueError("Downloaded file has incorrect size")
        if checksum(temp) != digest:
            raise ValueError("Downloaded file failed SHA-256 verification")
        # Atomic create without overwriting a file added by a concurrent process.
        if os.name == "nt":
            temp.rename(path)  # Windows refuses to rename onto an existing file.
        else:
            path.hardlink_to(temp)
    return "installed and verified"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download selected weights, defaulting to the Qwen baseline")
    parser.add_argument("--id", choices=[*FILES, *(r["id"] for r in catalog())])
    parser.add_argument("--all", action="store_true", help="Include optional catalog variants")
    args = parser.parse_args()
    failed = False
    from aqos import registry
    rows = registry.load()
    if args.all or args.id:
        for item in catalog():
            registry.validate(item)
            if not Path(item["file"]).resolve().is_relative_to(Path("models").resolve()):
                parser.error("Catalog target outside models/")
            rows.append(item)
    for row in rows:
        if args.id and row["id"] != args.id:
            continue
        try:
            print(row["id"], install(row,args.download,progress=lambda s:print(s,flush=True)),flush=True)
        except (OSError,ValueError,KeyError) as exc:
            print(row["id"],str(exc))
            failed = True
    if not failed:
        print("All requested GGUF files verified. Inference readiness is checked separately.")
    raise SystemExit(int(failed))
