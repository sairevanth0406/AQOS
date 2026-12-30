"""Measure a pair of resident requests per process, then replace the worker."""
import argparse
import time

from aqos import core, devices
from benchmarks import study

PROMPTS = ("What is 2 + 2? Answer with a number.", "What is 3 + 3? Answer with a number.")


def sequence(rows, profiles, repeat, probe=core.hardware, execute=core.execute):
    previous = None
    for index, candidate in enumerate(rows):
        row = study.artifact(candidate)
        target = candidate["target"]
        order = (repeat + index) % 2
        first, second = [core.analyze(PROMPTS[i], limit=12) for i in (order, 1-order)]
        entry = dict(candidate=candidate["id"], repeat=repeat, order=order,
                     previous=previous["candidate"] if previous else None)
        hw = probe()
        entry["hardware"] = hw
        skip = study.reason(candidate, first, hw, profiles) or study.reason(candidate, second, hw, profiles)
        if skip:
            yield dict(entry, skipped=skip)
            previous = None
            continue
        result = execute(row, first, followup=second,
                         gpu_python=devices.PYTHON if target == "cuda" else None)
        warm = result["warm"]
        version = profiles[row["id"]]["runtime"] if target == "cuda" else row["identity"]["runtime"]
        for response in (result, warm):
            core.verify_generation(row, response)
            if response["device"] != target or response["runtime_version"] != version:
                raise core.WorkerFailure("Device or version mismatch")
        if not result["worker_pid"] or result["worker_pid"] != warm["worker_pid"]:
            raise core.WorkerFailure("Worker changed during reuse")
        entry.update(cold_s=result["cold_s"], warm_s=result["warm_elapsed_s"],
                     release_s=result["release_s"], load_s=result["load_s"],
                     verification_s=result["verification_s"], peak_mb=result["peak_mb"],
                     runtime=version, digest=result["executed_digest"],
                     tokens=[result["tokens"], warm["tokens"]])
        if previous:
            entry["transition_s"] = previous["release_s"] + entry["cold_s"]
        previous = entry
        yield entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs=2, default=["q4", "q8"])
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--repeats", type=int, choices=range(1, 11), default=4)
    args = parser.parse_args()
    profiles = devices.profiles()
    rows = study.candidates(core.bank(), args.variants, [args.device], profiles)
    path = core.LOCAL / "switching" / str(time.time_ns()) / "events.jsonl"
    print(path, flush=True)
    skipped = 0
    for i in range(args.repeats):
        for event in sequence(rows[::-1] if (i//2)%2 else rows, profiles, i):
            core.log(path, event)
            skipped += int("skipped" in event)
    if skipped:
        raise SystemExit(f"Incomplete run with {skipped} skipped workers")


if __name__ == "__main__":
    main()
