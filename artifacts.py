"""Pinned, opt-in provisioning. The inference path never downloads weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

SOURCE = "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF"
REVISION = "9217f5db79a29953eb74d5343926648285ec7e67"
# Published SHA-256 values from the publisher's GGUF file pages.
FILES = {
    "f16": ("fp16", "8e0ae26000627ed62de0e78e41860af70094558b9d2913385c842a6aa06cf3fc", 1270),
    "q8": ("q8_0", "ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e", 676),
    "q4": ("q4_k_m", "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", 491),
}


def source(key):
    suffix, digest, mb = FILES[key]
    name = "qwen2.5-0.5b-instruct-" + suffix + ".gguf"
    return f"{SOURCE}/resolve/{REVISION}/{name}", digest, mb


def checksum(path):
    with Path(path).open("rb") as stream:
        if stream.read(4) != b"GGUF":
            raise ValueError("Invalid GGUF header")
        stream.seek(0)
        return hashlib.file_digest(stream, "sha256").hexdigest()


def install(row, download=False, opener=urllib.request.urlopen):
    path = Path(row["file"])
    url, digest, mb = source(row["id"])
    if row.get("sha256") != digest:
        raise ValueError("Registry and source digest differ")
    if path.exists():
        if checksum(path) != digest:
            raise ValueError("Existing file differs. Preserve it and choose a clean destination.")
        return "verified"
    if not download:
        raise FileNotFoundError(f"Missing {path} (about {mb} MB)")
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < (mb+100)*10**6:
        raise OSError("Insufficient free disk space")
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        temp = Path(stage)/"download"
        with opener(url,timeout=60) as response, temp.open("xb") as target:
            while block := response.read(1024*1024):
                if target.tell()+len(block) > (mb+50)*10**6:
                    raise ValueError("Download larger than expected")
                target.write(block)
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
    parser.add_argument("--download", action="store_true", help="Download missing weights (about 2.44 GB total)")
    parser.add_argument("--id", choices=list(FILES))
    args = parser.parse_args()
    failed = False
    for row in json.loads(Path("bank.json").read_text(encoding="utf8")):
        if args.id and row["id"] != args.id:
            continue
        try:
            print(row["id"], install(row,args.download))
        except (OSError,ValueError,KeyError) as exc:
            print(row["id"],str(exc))
            failed = True
    raise SystemExit(int(failed))
