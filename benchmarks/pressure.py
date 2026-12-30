"""Single measured contention probe. No synthetic memory caps."""
import argparse
from contextlib import contextmanager
from multiprocessing import Event, Process
import time

import psutil

from aqos import core, devices, vram
from benchmarks import evaluation, study

RAM_MB = 128


def spin(stop, ready):
    deadline = time.monotonic() + 210
    ready.set()
    while not stop.is_set() and time.monotonic() < deadline:
        end = time.monotonic() + .025
        while time.monotonic() < end:
            pass
        stop.wait(.025)


@contextmanager
def load(mode):
    if mode == "cpu":
        stop, ready = Event(), Event()
        child = Process(target=spin, args=(stop, ready), daemon=True)
        child.start()
        try:
            if not ready.wait(5):
                raise RuntimeError("CPU helper failed to start")
            yield child
        finally:
            stop.set()
            child.join(2)
            if child.is_alive():
                child.terminate()
                child.join(2)
    elif mode == "ram":
        block = bytearray(RAM_MB * 2**20)
        for offset in range(0, len(block), 4096):
            block[offset] = 1
        try:
            yield None
        finally:
            del block
    else:
        yield None


def check(mode, candidate, hw):
    if mode == "ram" and core.budget(hw) < candidate["ram_mb"] + RAM_MB:
        return "Insufficient host headroom for RAM probe"
    if mode == "gpu" and candidate["target"] != "cuda":
        return "GPU probe needs CUDA"
    if candidate["target"] == "cuda":
        gpu = hw.get("gpu") or []
        if len(gpu) != 1:
            return "Missing GPU telemetry"
        pct = gpu[0]["utilization_pct"]
        if not (20 <= pct < 80 if mode == "gpu" else 0 <= pct < 20):
            return "Outside requested GPU load band"


def probe(mode, candidate, case, profiles, monitor, hardware=core.hardware, execute=core.execute):
    analysis = study.analyze_case(case)
    before = hardware()
    result = dict(mode=mode, candidate=candidate["id"], case=case["id"], before=before)
    reason = check(mode, candidate, before) or study.reason(candidate, analysis, before, profiles)
    if reason:
        return dict(result, skipped=True, error=reason)
    with load(mode) as helper:
        time.sleep(.6)
        hw = hardware()
        result["launch"] = hw
        if candidate["target"] == "cuda":
            reason = check(mode, candidate, hw) or monitor.reason
            if reason:
                return dict(result, skipped=True, error=reason)
        samples = []

        def measured(row, a, *, gpu_python, sample):
            def observe():
                if sample:
                    sample()
                if helper and not helper.is_alive():
                    raise core.WorkerFailure("CPU helper stopped early")
                now = time.monotonic()
                if not samples or now - samples[-1][0] >= .2:
                    samples.append((now, psutil.cpu_percent(), psutil.virtual_memory().available//2**20))
            return execute(row, a, gpu_python=gpu_python, sample=observe)

        trial = study.attempt(candidate, analysis, case, hw, profiles, monitor, measured)
        result.update(trial)
        result["host_samples"] = len(samples)
        if samples:
            result["minimum_free_mb"] = min(x[2] for x in samples)
            result["mean_cpu_pct"] = sum(x[1] for x in samples)/len(samples)
        if candidate["target"] == "cuda" and not trial.get("error") and trial.get("vram_warning"):
            result["error"] = "Incomplete GPU telemetry"
    result["after"] = hardware()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["baseline","cpu","ram","gpu"])
    parser.add_argument("--device", choices=["cpu","cuda"], default="cpu")
    parser.add_argument("--variant", default="q4")
    args = parser.parse_args()
    profiles = devices.profiles()
    candidate, = study.candidates(core.bank(), [args.variant], [args.device], profiles)
    case = next(c for c in evaluation.cases() if c["split"] == "train")
    with vram.Monitor() as monitor:
        result = probe(args.mode, candidate, case, profiles, monitor)
    path = core.LOCAL / "pressure" / str(time.time_ns()) / "trial.jsonl"
    core.log(path, result)
    print(path)
    if result.get("error"):
        raise SystemExit(result["error"])


if __name__ == "__main__":
    main()
