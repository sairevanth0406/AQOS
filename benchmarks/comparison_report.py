"""Write a reproducible C15 comparison beside a local study."""
import argparse
import json
from pathlib import Path

from benchmarks import compare, evaluation, optimizer, study


def number(value):
    return "n/a" if value is None else f"{value:.4f}"


def markdown(report):
    policies = report["policies"]
    best = report["best_observed_baseline"]
    delta = policies[best]["paired"]["score"]
    lines = [
        "# AQOS paired validation report",
        "",
        f"Balanced AQOS versus the highest observed baseline ({best}) had a group-mean score difference of "
        f"{number(delta['delta'])} across {delta['groups']} validation groups.",
        "",
        f"Training slots {report['training_slots']} · Validation slots {report['validation_slots']} · "
        f"Bootstrap draws {report['bootstrap']['draws']} · Seed {report['bootstrap']['seed']}",
        "",
        "First-choice cold replay only. Positive score differences favor balanced AQOS. Intervals are "
        "pointwise 95% paired bootstrap estimates by prompt family. Selecting the highest baseline "
        "after observing results introduces selection bias. This is exploratory validation.",
        "",
    ]
    counts = report["audit"]
    lines += [f"All study attempts — {counts.get('success',0)} successful, {counts.get('failed',0)} failed, "
              f"{counts.get('skipped',0)} skipped, {report['vram_warnings']} GPU telemetry warnings.", ""]
    if report["constant_targets"]:
        lines += ["Constant prediction targets - " + ", ".join(report["constant_targets"]) +
                  ". These targets do not demonstrate learned discrimination.", ""]
    if counts.get("skipped") or counts.get("failed") or report["vram_warnings"]:
        lines += ["**Incomplete evidence.** Inspect the raw records before interpreting differences.", ""]
    lines += [
        "| Policy | Success / total | Quality | Score | p50 s | p95 s | Score difference | 95% interval | Choices changed |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |"]
    for name, stats in policies.items():
        score = stats["paired"]["score"]
        bounds = score["ci95"]
        interval = "n/a" if bounds is None else " to ".join(map(number,bounds))
        lines.append(f"| {name} | {stats['counts'].get('success',0)}/{stats['n']} | "
                     f"{number(stats['quality'])} | {number(stats['score'])} | "
                     f"{number(stats['elapsed_s']['p50'])} | {number(stats['elapsed_s']['p95'])} | "
                     f"{number(score['delta'])} | {interval} | {stats['different_choices']} |")
    lines += ["", "Policy means weight validation slots equally. Paired differences weight families equally. "
              "Misses count as zero quality and score −1. Latency percentiles cover successful requests only.",
              "", "## Balanced AQOS and heuristic by task", "",
              "| Task | Slots | Balanced quality | Heuristic quality | Balanced strict quality |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for task, stats in policies[compare.PRIMARY]["tasks"].items():
        baseline = policies["heuristic"]["tasks"][task]
        lines.append(f"| {task} | {stats['n']} | {number(stats['quality'])} | "
                     f"{number(baseline['quality'])} | {number(stats['strict_quality'])} |")
    scenario = report["switching_sensitivity"]
    if scenario:
        lines += ["", f"Hypothetical resident adjustment changed {scenario['changed']} of "
                  f"{scenario['eligible']} eligible decisions. This does not measure savings."]
    lines += ["", "See comparison.json for paired counts, individual policy choices, strict scoring, "
              "memory, throughput and per-task metrics. No live retries, refusal labels or routing "
              "overhead were measured in this replay.", ""]
    return "\n".join(lines)


def run(folder, events=None, current=None, draws=2000, seed=42):
    config = json.loads((folder/"inputs.json").read_text(encoding="utf8"))
    if config["dataset"] == "candidate":
        path = Path("data/candidate_cases.json")
        lock = json.loads(Path("data/development_lock.json").read_text(encoding="utf8"))
        freeze = study.verify_development(config["cases"],lock,
                                           Path(evaluation.__file__).read_text(encoding="utf8"))
        if any(config[k] != v for k,v in freeze.items()) or config["cases"] != evaluation.cases(path):
            raise ValueError("Development lock mismatch")
    elif config["dataset"] != "pilot" or config["cases"] != evaluation.cases():
        raise ValueError("Expected a complete public pilot or frozen development run")
    groups = [json.loads(line) for line in (folder/"trials.jsonl").read_text(encoding="utf8").splitlines()]
    scenario = None
    if events:
        records = [json.loads(line) for line in events.read_text(encoding="utf8").splitlines()]
        scenario = optimizer.residence(records,current,config["rows"])
        row = next(r for r in config["rows"] if r["id"] == current)
        runtime = (row["identity"]["runtime"] if row["target"] == "cpu"
                   else config["profiles"][row["artifact_id"]]["runtime"])
        if any(e["runtime"] != runtime for e in records if e["candidate"] == current):
            raise ValueError("Switching probe runtime mismatch")
    report = compare.evaluate(config,groups,draws,seed,scenario)
    serialized = json.dumps(report,indent=2,allow_nan=False)
    summary = markdown(report)
    (folder/"comparison.json").write_text(serialized,encoding="utf8")
    (folder/"comparison.md").write_text(summary,encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("--events",type=Path)
    parser.add_argument("--current")
    args = parser.parse_args()
    if bool(args.events) != bool(args.current):
        parser.error("Supply both --events and --current for sensitivity analysis")
    try:
        run(args.run_dir,args.events,args.current)
    except (ValueError,KeyError,TypeError,OSError) as exc:
        parser.error(str(exc))
    print(args.run_dir/"comparison.md")


if __name__ == "__main__":
    main()
