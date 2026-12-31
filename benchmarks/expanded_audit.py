"""Audit a physical C12.7 run without training a policy or reading the holdout."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean

from benchmarks import compare, evaluation, study


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate_slots(config, groups, attempts):
    budgets = {c["id"]: c["limit"] for c in config["cases"]}
    slots = {(g["id"], g["repeat"], key): t for g in groups for key, t in g["trials"].items()}
    if len(slots) != config["planned"]:
        raise ValueError("Missing trial slots")
    for a in attempts:
        key = (a["case"], a["repeat"], a["candidate"])
        trial = slots.pop(key, None)
        if trial is None or a != dict(trial, case=key[0], repeat=key[1], candidate=key[2],
                                     schema=config["schema"], budget=budgets[key[0]]):
            raise ValueError("Duplicated or inconsistent attempt")
    if slots:
        raise ValueError("Missing attempts")


def describe(records):
    valid = [t for t in records if "error" not in t]
    skipped = sum(bool(t.get("skipped")) for t in records)
    stats = dict(success=len(valid), skipped=skipped, failed=len(records)-len(valid)-skipped,
                 reasons=dict(Counter(t["error"] for t in records if "error" in t)),
                 finish=dict(Counter(t.get("finish_reason") or "unknown" for t in valid)),
                 truncated=sum(t.get("truncated") is True for t in valid),
                 unknown=sum(t.get("truncated") is None for t in valid),
                 changed=sum(t["strict_quality"] != t["quality"] for t in valid),
                 warnings=sum(bool(t.get("vram_warning")) for t in records),
                 read_errors=sum(t.get("vram_read_errors", 0) for t in records))
    if valid:
        for key in ("elapsed_s", "strict_quality", "quality"):
            stats[key] = fmean(t[key] for t in valid)
    return stats


def audit(folder):
    config = read(folder/"inputs.json")
    frozen = study.verify_development(config["cases"], read(Path("data/development_lock.json")),
                                      Path(evaluation.__file__).read_text(encoding="utf8"))
    ids = {v+"@"+d for v in study.EXPANDED for d in ("cpu", "cuda")}
    if (config["dataset"] != "candidate" or config["planned"] != 6720 or config["repeats"] != 3
            or {r["id"] for r in config["rows"]} != ids
            or any(config[k] != v for k,v in frozen.items())):
        raise ValueError("Unexpected inventory or freeze")
    def lines(name):
        with (folder/name).open(encoding="utf8") as stream:
            return [json.loads(line) for line in stream]
    groups = lines("trials.jsonl")
    compare.validate(config, groups)
    attempts = lines("attempts.jsonl")
    validate_slots(config, groups, attempts)
    if study.report(groups, config["rows"]) != read(folder/"summary.json"):
        raise ValueError("Summary differs from trials")
    return dict(total=describe(attempts), devices={
        device: describe([a for a in attempts if a["requested_device"] == device])
        for device in ("cpu", "cuda")})


def marker(run):
    return f"<!-- C12.7 {run} -->"


def update(spec, run, message):
    text = spec.read_text(encoding="utf8")
    tag = marker(run)
    if text.count(tag) != 1:
        raise ValueError("No unique pending run marker. Preserve current spec.")
    tmp = spec.with_suffix(".c127.tmp")
    with tmp.open("x", encoding="utf8") as output:
        output.write(text.replace(tag, message))
    tmp.replace(spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--update-spec", action="store_true")
    args = parser.parse_args()
    folder = args.folder
    try:
        result = audit(folder)
    except (OSError, ValueError, KeyError, TypeError):
        if args.update_spec:
            update(Path("SPEC.md"), folder.name, "**Audit incomplete.** Check the local run logs and file integrity before using any results.")
        raise
    report = json.dumps(result, indent=2)
    (folder/"expanded_audit.json").write_text(report, encoding="utf8")
    print(report)
    if args.update_spec:
        t = result["total"]
        status = "Incomplete comparison" if any(t[k] for k in (
            "failed", "skipped", "warnings", "read_errors")) else "All trials successful"
        message = (f"**{status}.** Verified 6,720 slot records across 420 case repetitions. "
                   f"{t['success']} succeeded, {t['skipped']} skipped and {t['failed']} failed. "
                   f"Successful responses included {t['truncated']} length stops, {t['unknown']} unknown stops "
                   f"and {t['changed']} strict versus extracted score differences. "
                   f"GPU telemetry recorded {t['warnings']} warnings and {t['read_errors']} read errors. "
                   "Review expanded_audit.json and summary.json before closing the checkpoint.")
        update(Path("SPEC.md"), folder.name, message)


if __name__ == "__main__":
    main()
