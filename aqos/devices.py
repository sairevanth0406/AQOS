"""Optional CUDA chat worker. The reference CPU pilot remains independent."""
from pathlib import Path
import json
import os
from aqos import core

PYTHON = Path("local/gpu-env") / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
PROFILES = Path("local/gpu-profiles.json")


def gpu_version():
    packages = PYTHON.parents[1]/"Lib"/"site-packages"
    versions = list(packages.glob("llama_cpp_python-*.dist-info"))
    return versions[0].name.removesuffix(".dist-info").removeprefix("llama_cpp_python-") if len(versions)==1 else None


def profiles():
    if not PYTHON.is_file():
        return {}
    try:
        data = json.loads(PROFILES.read_text(encoding="utf8"))
        version = gpu_version()
        return {k:v for k,v in data.items() if isinstance(v,dict) and version and v.get("runtime")==version} if isinstance(data,dict) else {}
    except (ValueError, OSError):
        return {}


def candidate(row, hw, records):
    devices = hw.get("gpu") or []
    if len(devices) != 1 or devices[0]["index"] != 0:
        return False
    gpu = devices[0]
    record = records.get(row["id"], {})
    return (record.get("identity") == row.get("identity") and row.get("ready")
            and record.get("name") == gpu["name"] and gpu["utilization_pct"] < 80
            and core.valid_peak(record.get("vram_mb"))
            and gpu["free_mb"] >= record["vram_mb"] + 512)


def run(row, analysis, *, force_cpu=False):
    records = {} if force_cpu else profiles()
    hw = core.hardware()
    if not core.feasible(row, analysis, hw):
        raise core.WorkerFailure("Insufficient RAM before launch")
    if records and candidate(row, hw, records):
        try:
            result = core.execute(row, analysis, gpu_python=PYTHON)
            if result["runtime_version"] != records[row["id"]]["runtime"]:
                raise core.WorkerFailure("Changed CUDA runtime")
            return result
        except (OSError, ValueError, RuntimeError) as exc:
            if str(exc) == "Worker cleanup failed":
                raise
            if not core.feasible(row, analysis, core.hardware()):
                raise core.WorkerFailure("Insufficient RAM after CUDA failure") from exc
            result = core.execute(row, analysis)
            result["gpu_error"] = "CUDA failed, CPU retry succeeded"
            return result
    return core.execute(row, analysis)


def calibrate(selected=None, progress=print):
    if not PYTHON.is_file():
        raise RuntimeError("Install the separate GPU environment first")
    records = profiles() if selected is not None else {}
    rows = core.bank()
    if selected is not None and (not selected or not set(selected) <= {r["id"] for r in rows}):
        progress("Select installed variant IDs for CUDA calibration")
        return False
    passed = set()
    for row in rows:
        if selected is not None and row["id"] not in selected:
            continue
        records.pop(row["id"], None)
        if not row["ready"]:
            continue
        progress("Checking CUDA for " + row["id"])
        # Provision for weights, context and working buffers in addition to the reserve.
        estimate = row["identity"]["size"] // 2**20 + 1024
        for length in (0, 80):
            a = core.analyze("What is 2 + 2?", context="Local GPU check. " * length, limit=12)
            hw = core.hardware()
            devices = hw.get("gpu") or []
            if (len(devices) != 1 or devices[0]["index"] != 0 or not core.feasible(row,a,hw)
                    or devices[0]["free_mb"] < estimate + 512 or devices[0]["utilization_pct"] >= 80):
                print(row["id"], "insufficient capacity")
                break
            try:
                result = core.execute(row,a,gpu_python=PYTHON)
            except core.WorkerFailure as exc:
                if str(exc) == "Worker cleanup failed":
                    raise
                print(row["id"], str(exc))
                break
            print(row["id"], result["device"], result["runtime_version"], round(result["elapsed_s"],2))
        else:
            passed.add(row["id"])
            records[row["id"]] = dict(identity=row["identity"], name=devices[0]["name"],
                vram_mb=estimate, runtime=result["runtime_version"])
    tmp = PROFILES.with_suffix(".tmp")
    tmp.write_text(json.dumps(records,indent=2),encoding="utf8")
    tmp.replace(PROFILES)
    return bool(passed) if selected is None else set(selected) <= passed


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", help="Only calibrate these CPU-approved IDs")
    raise SystemExit(int(not calibrate(parser.parse_args().variants)))
