"""Report capabilities without exposing user names, environment variables or paths."""
from importlib import metadata
import json
import platform
import shutil
import time
import psutil
from aqos import core


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def report():
    sample = core.hardware()
    return {
        "captured_at": time.time(),
        "os": platform.system(),
        "release": platform.release(),
        "python": platform.python_version(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "physical_cores": psutil.cpu_count(logical=False),
        "snapshot": sample,
        "available_ram_after_reserve_mb": max(0, core.budget(sample)),
        "free_disk_mb": shutil.disk_usage(".").free // 2**20,
        "configured_backend": "llama.cpp CPU",
        "gpu_telemetry": "available" if sample["gpu"] else "unknown",
        "packages": {p: version(p) for p in (
            "psutil", "fastapi", "uvicorn", "llama-cpp-python",
            "scikit-learn", "nvidia-ml-py"
        )},
        "variants": [
            {"id": r["id"], "ready": r["ready"],
             "estimated_ram_mb": r["ram_mb"],
             "estimated_ram_fits_now": r["ram_mb"] <= core.budget(sample)}
            for r in core.bank()
        ],
    }


if __name__ == "__main__":
    result = report()
    core.log(core.LOCAL / "diagnostics.jsonl", result)
    print(json.dumps(result, indent=2))
