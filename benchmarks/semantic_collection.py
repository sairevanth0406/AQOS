"""Offline integrity and coverage checks for step 4. Never grade or print replies."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

from benchmarks import semantic_validation as frozen


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check_trial(record, slot, case, model, runtime):
    trial = record["trial"]
    expected_input = {key: case[key] for key in ("prompt", "history", "context", "limit")}
    if (record["slot"] != slot or record["input"] != expected_input
            or not isinstance(record["answer"], str) or not record["answer"].strip()
            or {"quality", "strict_quality", "score", "verdict", "error", "skipped"} & trial.keys()):
        raise ValueError("Invalid input or response")
    expected = dict(device="cuda", executed_id=model["artifact_id"], executed_model_id=model["model_id"],
                    executed_format=model["format"], executed_digest=model["sha256"],
                    runtime_version=runtime, timing_condition="single-efficiency-core-10",
                    cpu_affinity=[10], n_threads=1, n_threads_batch=1, output_limit=case["limit"])
    if any(trial[key] != value for key, value in expected.items()):
        raise ValueError("Device, worker restrictions, model or runtime changed")
    if (trial["finish_reason"] not in ("stop", "length")
            or trial["truncated"] != (trial["finish_reason"] == "length")
            or bool(trial["history_tokens"]) != bool(case["history"])
            or trial["vram_read_errors"] or trial["vram_warning"] or trial["vram_samples"] < 2):
        raise ValueError("Invalid finish reason, history or GPU telemetry")


def trace(path):
    with path.open(encoding="utf8", newline="") as stream:
        samples = list(csv.reader(stream))
    times = [datetime.fromisoformat(r[0]) for r in samples]
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    if not gaps or min(gaps) <= 0 or max(gaps) > 2.5:
        raise ValueError("Missing or stale temperature samples")
    if any(r[4] not in ("ready", "watch", "cool", "stop")
           or not 10 <= float(r[2]) <= 115 or not 10 <= float(r[3]) <= 115 for r in samples):
        raise ValueError("Invalid thermal samples")
    result = dict(samples=len(samples), max_gap_s=max(gaps), start=samples[0][0], end=samples[-1][0],
                  duration_s=(times[-1] - times[0]).total_seconds(),
                  cool_samples=sum(r[4] == "cool" for r in samples),
                  stop_samples=sum(r[4] == "stop" for r in samples))
    for label in ["all"] + [f"diagnostic-{i}" for i in range(1, 7)]:
        rows = [r for r in samples if label == "all" or r[1] == label]
        if not rows:
            raise ValueError(f"No temperatures for {label}")
        result[label] = dict(cpu_proxy_max_c=max(float(r[2]) for r in rows),
                             gpu_max_c=max(float(r[3]) for r in rows))
    return result


def audit(directory, source):
    if any((directory / f).exists() for f in ("running.lock", "inflight.json")):
        raise ValueError("Collection is active or an attempt has not been confirmed")
    slots = frozen.verify()
    plan = read(directory / "plan.json")
    config = read(source / "source" / source.name / "inputs.json")
    if (plan["slots"] != slots or plan["run"] != source.name
            or plan["freeze"] != config["development_sha256"]
            or plan["freeze"] != frozen.read(frozen.LOCK)["development_sha256"]
            or plan["lock"] != frozen.digest((frozen.ROOT / frozen.LOCK).read_text(encoding="utf8"))
            or plan["batch"] != 8 or plan["thresholds"] != [80, 76, 90, 80]
            or plan["worker"] != sha(source / "thermal" / "single_worker.py")
            or plan["guard"] != sha(source / "thermal" / "guard8.py")
            or plan["script"] != sha(directory / "runner.py")):
        raise ValueError("Unexpected collection plan or changed controller")
    signature = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    paths = sorted((directory / "responses").glob("*.json"))
    checksums = read(directory / "digests.json")
    if len(paths) != len(slots) or set(checksums) != {p.name for p in paths}:
        raise ValueError("Incomplete collection")
    cases = {c["id"]: c for c in frozen.read(frozen.BANK)}
    models = {r["id"]: r for r in config["rows"]}
    counts = {key: Counter() for key in ("task", "style", "candidate", "finish")}
    for i, (path, slot) in enumerate(zip(paths, slots)):
        data = path.read_bytes()
        if path.name != f"{i:02}.json" or hashlib.sha256(data).hexdigest() != checksums[path.name]:
            raise ValueError("Index or checksum mismatch")
        r = json.loads(data)
        if r["plan"] != signature or r["index"] != i:
            raise ValueError("Response belongs to another slot or plan")
        case, model = cases[slot["case"]], models[slot["candidate"]]
        check_trial(r, slot, case, model, config["profiles"][model["artifact_id"]]["runtime"])
        counts["task"][case["task"]] += 1
        counts["style"][case["style"]] += 1
        counts["candidate"][slot["candidate"]] += 1
        counts["finish"][r["trial"]["finish_reason"]] += 1
    return dict(responses=len(paths), counts=counts, failures=len(list(directory.glob("error-*.json"))),
                temperatures=trace(directory / "temperatures.csv"),
                manifest_sha256=sha(directory / "digests.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.source), indent=2))
