"""Replay a completed C12.7f response diagnostic offline. No model loading."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from aqos import core
from benchmarks import checkpoint, response_diagnostic as diagnostic
from benchmarks.expanded_audit import read


def load_records(directory, source):
    plan = read(directory / "plan.json")
    config = read(source / "source" / source.name / "inputs.json")
    checkpoint.check_manifest(config)
    slots = diagnostic.design(config["cases"])
    if (plan["run"] != source.name or plan["slots"] != slots or len(slots) != 40
            or plan["freeze"] != config["development_sha256"]
            or plan["scorer"] != config["evaluation_sha256_lf"]
            or plan["batch"] != 8 or plan["thresholds"] != [80, 76, 90, 80]):
        raise ValueError("Diagnostic plan mismatch")
    signature = core.signature(plan)
    paths = sorted((directory / "responses").glob("*.json"))
    digests = read(directory / "digests.json")
    reviews = read(directory / "review.json")
    if (len(paths) != len(slots) or set(reviews) != set(digests)
            or digests != {p.name: checkpoint.digest(p) for p in paths}):
        raise ValueError("Incomplete review or changed raw records")

    records = []
    for i, (path, slot) in enumerate(zip(paths, slots)):
        record = read(path)
        if path.name != f"{i:02}.json" or record["index"] != i or record["plan"] != signature:
            raise ValueError("Record index or plan mismatch")
        grades = diagnostic.verify(config, slot, record)
        review = reviews[path.name]
        verdict = review["verdict"]
        if (review["sha256"] != digests[path.name] or not review["note"].strip()
                or verdict not in {"correct", "wrong", "unresolved"}
                or (grades["quality"] and verdict != "correct")):
            raise ValueError(f"Check review for {path.name}")
        probe = slot["probe"]
        records.append(dict(file=path.name, model=slot["candidate"], source=probe["source"],
                            task=probe["task"], factors=probe["factors"], probe=probe["id"],
                            strict=bool(grades["strict_quality"]), credited=bool(grades["quality"]),
                            length=record["trial"]["truncated"], verdict=verdict,
                            correct=verdict == "correct", note=review["note"]))
    return records


def counts(records):
    return dict(n=len(records), strict=sum(r["strict"] for r in records),
                credited=sum(r["credited"] for r in records),
                correct=sum(r["correct"] for r in records),
                wrong=sum(r["verdict"] == "wrong" for r in records),
                unresolved=sum(r["verdict"] == "unresolved" for r in records),
                length=sum(r["length"] for r in records))


def contrast(records, factor, first, second):
    """Pair within the same model, problem and all remaining factors."""
    pairs = defaultdict(dict)
    for r in records:
        other = dict(r["factors"])
        level = other.pop(factor)
        # Both nested context tables have the same lookup and key.
        problem = "parcel" if r["task"] == "context" else r["source"]
        pair = pairs[r["model"], problem, tuple(sorted(other.items()))]
        if level in pair:
            raise ValueError("Duplicate factor level")
        pair[level] = r
    if not pairs or any(set(p) != {first, second} for p in pairs.values()):
        raise ValueError("Missing matched observation")
    result = dict(first=first, second=second, pairs=len(pairs))
    for metric in ("credited", "correct"):
        result[metric] = dict(
            both=sum(p[first][metric] and p[second][metric] for p in pairs.values()),
            first_only=sum(p[first][metric] and not p[second][metric] for p in pairs.values()),
            second_only=sum(p[second][metric] and not p[first][metric] for p in pairs.values()),
            neither=sum(not p[first][metric] and not p[second][metric] for p in pairs.values()))
    return result


def temperatures(path):
    with path.open(encoding="utf8", newline="") as stream:
        samples = list(csv.reader(stream))
    times = [datetime.fromisoformat(row[0]) for row in samples]
    if len(times) < 2:
        raise ValueError("Missing thermal trace")
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    if min(gaps) <= 0 or max(gaps) > 2.5:
        raise ValueError("Non-monotonic or stale thermal trace")
    result = dict(first=samples[0][0], last=samples[-1][0], max_gap_s=max(gaps))
    for phase in ["all"] + [f"diagnostic-{i}" for i in range(1, 6)]:
        rows = [r for r in samples if phase == "all" or r[1] == phase]
        if not rows or any(r[4] not in {"ready", "watch", "cool", "stop"}
                           or not 10 <= float(r[2]) <= 115 or not 10 <= float(r[3]) <= 115
                           for r in rows):
            raise ValueError("Missing batch or invalid temperatures")
        result[phase] = dict(samples=len(rows), cpu_proxy_max_c=max(float(r[2]) for r in rows),
                             gpu_max_c=max(float(r[3]) for r in rows),
                             cool_samples=sum(r[4] == "cool" for r in rows),
                             stop_samples=sum(r[4] == "stop" for r in rows))
    return result


def summarize(records):
    by_task = defaultdict(list)
    by_model = defaultdict(list)
    for r in records:
        by_task[r["task"]].append(r)
        by_model[r["model"]].append(r)
    code, context = by_task["code"], by_task["context"]
    paired = dict(
        code_form=contrast(code, "form", "print", "expression"),
        code_turn=contrast(code, "turn", "direct", "history"),
        context_layout=contrast(context, "order", "id-first", "tag-first"),
        context_length=contrast(context, "size", 3, 62),
        context_position=contrast(context, "position", 1, 3),
        math_turn=contrast(by_task["math"], "turn", "direct", "history"),
        reasoning_turn=contrast(by_task["reasoning"], "turn", "direct", "history"))
    return dict(overall=counts(records),
                tasks={k: counts(v) for k, v in by_task.items()},
                models={k: counts(v) for k, v in by_model.items()},
                finish={k: counts([r for r in records if r["length"] == length])
                        for k, length in (("stop", False), ("length", True))},
                paired=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path, help="Original reduced study directory")
    args = parser.parse_args()
    records = load_records(args.directory, args.source)
    report = summarize(records)
    report["temperatures"] = temperatures(args.directory / "temperatures.csv")
    report["records"] = records
    checkpoint.save(args.directory / "analysis.json", report)
    print(report["overall"])


if __name__ == "__main__":
    main()
