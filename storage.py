"""Model directory accounting. Never remove user files."""
from pathlib import Path
import os
import shutil
import json


def mib(name, default):
    value = int(os.environ.get(name, default))
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value * 2**20


def snapshot(root="models"):
    root = Path(root).resolve()
    volume = root
    while not volume.exists():
        volume = volume.parent
    usage = shutil.disk_usage(volume)
    installed = sum(p.stat().st_size for p in root.rglob("*")
                    if p.is_file() and p.resolve().is_relative_to(root))
    budget = mib("AQOS_MODEL_BUDGET_MIB", 10240)
    reserve = mib("AQOS_DISK_RESERVE_MIB", 2048)
    return dict(total_bytes=usage.total, free_bytes=usage.free, installed_bytes=installed,
                budget_bytes=budget, reserve_bytes=reserve,
                available_bytes=max(0, min(budget-installed, usage.free-reserve)))


def require_space(root, staging_bytes):
    state = snapshot(root)
    if staging_bytes <= 0 or staging_bytes > state["available_bytes"]:
        raise OSError(f"Need {staging_bytes} staging bytes, have {state['available_bytes']} after limits")
    return state


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=2))
