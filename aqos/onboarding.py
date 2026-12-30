"""Local inventory, recommendations and explicit, non-destructive provisioning."""
import json
import platform
from pathlib import Path
import psutil
from aqos import artifacts
from aqos import core
from aqos import prepare
from aqos import registry
from aqos import storage
from aqos import devices


def inventory():
    rows = {r["id"]:r for r in core.bank()}
    for r in artifacts.catalog():
        registry.validate(r)
        rows.setdefault(r["id"], dict(r, ready=False, state="missing"))
    downloadable = set(artifacts.BASE_SIZES) | {r["id"] for r in artifacts.catalog()}
    for key, row in rows.items():
        file = Path(row["file"])
        size = artifacts.BASE_SIZES.get(key, row.get("size_bytes", 0))
        row["downloadable"] = key in downloadable
        row["installed"] = file.is_file()
        row["size_bytes"] = size or (file.stat().st_size if file.is_file() else 0)
        row["download_bytes"] = 0 if file.is_file() else size
    return rows


def preferences():
    try:
        saved = json.loads((core.LOCAL/"selection.json").read_text(encoding="utf8"))
        if isinstance(saved, list) and all(isinstance(x, str) for x in saved):
            return saved
    except (ValueError, OSError):
        pass
    return []


def recommend(rows, hw, available):
    # Diversify families first, then precisions, accounting for incremental disk cost.
    targets = [4, 8, 16] if hw["cpu_count"] >= 4 and hw["cpu_pct"] < 85 else [4, 8]
    eligible = []
    for r in rows:
        if r["state"] == "invalid":
            reason = "Invalid local file"
        elif not r["installed"] and not r["downloadable"]:
            reason = "Local file required"
        elif r["ram_mb"] > core.budget(hw):
            reason = "Insufficient available RAM"
        elif r["download_bytes"] > available:
            reason = "Insufficient disk budget"
        else:
            reason = ""
            eligible.append(r)
        r["blocked"] = reason
    chosen, families, bits = [], set(), set()
    while eligible and len(chosen) < 3:
        options = [r for r in eligible if r["download_bytes"] <= available
                   and r["bits"] <= max(targets)]
        if not options:
            break
        target = targets[min(len(chosen), len(targets)-1)]
        r = min(options, key=lambda x: (x["bits"] in bits, x["family"].split("-")[0] in families,
            abs(x["bits"]-target), not x.get("gpu_ready"), not x["ready"], x["download_bytes"],
            x["ram_mb"], x["id"]))
        chosen.append(r["id"])
        available -= r["download_bytes"]
        families.add(r["family"].split("-")[0])
        bits.add(r["bits"])
        eligible.remove(r)
    return chosen


def scan():
    hw, space = core.hardware(), storage.snapshot()
    rows = list(inventory().values())
    records = devices.profiles()
    for row in rows:
        row["gpu_ready"] = bool(devices.candidate(row, hw, records))
    suggested = recommend(rows, hw, space["available_bytes"])
    return dict(hardware=hw, storage=space, variants=rows, suggested=suggested,
                gpu_enabled=any(r["gpu_ready"] for r in rows),
                selected=preferences(), os=platform.system()+" "+platform.release(),
                processor=platform.processor(), cores=psutil.cpu_count(logical=False),
                cpu_runtime=core.runtime_version())


def plan(ids):
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Select at least one variant without duplicates")
    report = scan()
    by_id = {r["id"]:r for r in report["variants"]}
    if any(k not in by_id or by_id[k]["blocked"] for k in ids):
        raise ValueError("Selection unavailable. Rescan resources.")
    rows = [by_id[k] for k in ids]
    if sum(r["download_bytes"] for r in rows) > report["storage"]["available_bytes"]:
        raise ValueError("Combined selection exceeds disk budget")
    return rows


def provision(rows, progress):
    pending = []
    for row in rows:
        key = row["id"]
        progress("Checking " + key)
        if row["downloadable"]:
            artifacts.install(row, download=not row["installed"], progress=progress)
        elif artifacts.checksum(row["file"]) != row["sha256"]:
            raise ValueError("Local file failed checksum")
        if not row["ready"]:
            pending.append(key)
    if pending and not prepare.calibrate(pending, progress):
        raise ValueError("Calibration failed. Inspect local/validation.jsonl")
    ids = [r["id"] for r in rows]
    ready = {r["id"] for r in core.bank() if r["ready"]}
    if not set(ids) <= ready:
        raise ValueError("Selected models require calibration")
    if devices.PYTHON.is_file() and core.hardware().get("gpu"):
        records = devices.profiles()
        missing = [r["id"] for r in core.bank() if r["id"] in ids
                   and records.get(r["id"], {}).get("identity") != r["identity"]]
        if missing:
            devices.calibrate(missing, progress)
    core.LOCAL.mkdir(exist_ok=True, parents=True)
    tmp = core.LOCAL/"selection.tmp"
    tmp.write_text(json.dumps(ids), encoding="utf8")
    tmp.replace(core.LOCAL/"selection.json")
