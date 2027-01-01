"""C12.7f coverage study. Only the explicit collect command can run inference."""
import argparse
from collections import Counter, defaultdict
import json
import os
import shutil
from pathlib import Path
from statistics import fmean, median
from tempfile import TemporaryDirectory

from aqos import core, vram
from benchmarks import checkpoint as cp, compare, expanded_audit as audit, study


def first_successes(groups):
    first = {}
    for group in groups:
        for key, trial in group["trials"].items():
            if "error" not in trial:
                first.setdefault((group["id"], key), trial)
    return first


def design(config, state, groups):
    """Filter the frozen schedule by coverage across *all* source repeats."""
    seen = set(first_successes(groups))
    tested = {g["id"] for g in groups}
    targets = []
    for case, _, rows in study.schedule(config["rows"], config["cases"],
                                        config["repeats"], config["seed"]):
        for row in rows:
            pair = case["id"], row["id"]
            if pair not in seen:
                seen.add(pair)
                targets.append(dict(case=case["id"], candidate=row["id"], split=case["split"],
                                    budget=case["limit"], device=row["target"],
                                    reason="gap" if case["id"] in tested else "unseen"))
    return dict(schema="c127f-1", source=state, freeze=config["development_sha256"],
                combinations=len(seen), targets=targets)


def source(folder):
    config = audit.read(folder/"inputs.json")
    cp.check_manifest(config)
    state, groups = cp.snapshot(folder, config)
    if not state["next_group"] or not groups or (folder/"summary.json").exists():
        raise ValueError("Expected a paused partial study")
    return config, groups, design(config, state, groups)


def prepare(run, output):
    checkpoint = core.LOCAL/"checkpoints"/run
    if (checkpoint/"running.lock").exists() or output.exists():
        raise ValueError("Source locked or existing plan. Use report for an existing plan.")
    original = core.LOCAL/"studies"/run
    saved = audit.read(checkpoint/"paused.json")
    if (original/"summary.json").exists():
        raise ValueError("Source already finished")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/"study"
        frozen = staged/"source"/run
        frozen.mkdir(parents=True)
        for name in cp.FILES:
            shutil.copyfile(original/name, frozen/name)
        _, _, plan = source(frozen)
        if (plan["source"] != saved or (checkpoint/"running.lock").exists()
                or saved != audit.read(checkpoint/"paused.json")):
            raise ValueError("Source checkpoint changed or does not match logs")
        cp.save(staged/"plan.json", plan)
        (staged/"results").mkdir()
        staged.rename(output)


def load(output):
    config, groups, plan = source(output/"source"/output.name)
    if audit.read(output/"plan.json") != plan:
        raise ValueError("Frozen plan or source changed")
    cases = {c["id"]: c for c in config["cases"]}
    rows = {r["id"]: r for r in config["rows"]}
    results = []
    signature = core.signature(plan)
    files = sorted((output/"results").iterdir())
    ledger = output/"digests.json"
    if ledger.exists() or files:
        if audit.read(ledger) != [cp.digest(path) for path in files]:
            raise ValueError("Results changed or missing")
    if len(files) > len(plan["targets"]):
        raise ValueError("Unexpected extra result")
    for i, path in enumerate(files):
        target = plan["targets"][i]
        item = audit.read(path)
        if (path.name != f"{i:04}.json" or item["plan"] != signature
                or item["target"] != target):
            raise ValueError("Missing, changed or out-of-order target")
        trial = item["trial"]
        row = rows[target["candidate"]]
        analysis = study.analyze_case(cases[target["case"]])
        compare.validate_trial(config, row, analysis, trial, admitted=True)
        if trial.get("skipped") and ("executed_id" in trial or "elapsed_s" in trial):
            raise ValueError("Ambiguous skipped result")
        if "error" not in trial and row["target"] == "cuda" and "vram_samples" not in trial:
            raise ValueError("Missing CUDA telemetry")
        results.append(trial)
    return config, groups, plan, results


def repeatability(groups):
    """Use the first two fully successful groups per prompt in collection order."""
    complete = defaultdict(list)
    for g in groups:
        if all("error" not in t for t in g["trials"].values()):
            complete[g["id"]].append(g["trials"])
    pairs = [(v[0], v[1]) for v in complete.values() if len(v) >= 2]
    trials = [(a[k], b[k]) for a, b in pairs for k in a]

    def winner(group, field, choose):
        return choose(group, key=lambda k: group[k][field])

    def agree(field, choose):
        return sum(winner(a, field, choose) == winner(b, field, choose) for a, b in pairs)

    return dict(prompts=len(pairs), matched=len(trials), same_best=agree("score", max),
                same_fastest=agree("elapsed_s", min),
                same_quality=sum(a["quality"] == b["quality"] for a, b in trials),
                same_strict=sum(a["strict_quality"] == b["strict_quality"] for a, b in trials),
                median_abs_relative_latency_change=median(
                    abs(b["elapsed_s"]/a["elapsed_s"]-1) for a, b in trials) if trials else None)


def report(config, groups, plan, results):
    targets = plan["targets"]
    selected = first_successes(groups)
    baseline = len(selected)
    for target, t in zip(targets, results):
        if "error" not in t:
            selected[target["case"], target["candidate"]] = t
    splits = {}
    for split in ("train", "validation"):
        ids = [c["id"] for c in config["cases"] if c["split"] == split]
        keys = [r["id"] for r in config["rows"]]
        covered = [i for i in ids if all((i, k) in selected for k in keys)]
        metrics = {}
        for key in keys:
            # Compare candidates on identical prompts, weighting each prompt once.
            records = [selected[i, key] for i in covered]
            metrics[key] = {field: fmean(t[field] for t in records) if records else None
                            for field in ("quality", "strict_quality", "elapsed_s", "score")}
        splits[split] = dict(prompts=len(ids), complete_prompts=len(covered),
                             covered=sum((i, k) in selected for i in ids for k in keys),
                             missing=[i for i in ids if i not in covered], means=metrics)
    original = [t for g in groups for t in g["trials"].values()]
    return dict(schema=plan["schema"], source=plan["source"]["run"], plan=core.signature(plan),
                original=audit.describe(original), original_covered=baseline,
                original_prompts=len({g["id"] for g in groups}), repeatability=repeatability(groups),
                targets=len(targets), reasons=dict(Counter(t["reason"] for t in targets)),
                supplementary=audit.describe(results), pending=len(targets)-len(results),
                unresolved=[t for t, r in zip(targets, results) if "error" in r],
                combinations=plan["combinations"], covered=len(selected),
                coverage_complete=len(selected) == plan["combinations"], splits=splits)


def collect(output, config, plan, start, limit, monitor):
    targets = plan["targets"]
    rows = {r["id"]: r for r in config["rows"]}
    cases = {c["id"]: c for c in config["cases"]}
    signature = core.signature(plan)
    digests = audit.read(output/"digests.json") if start else []
    for i in range(start, min(start+limit, len(targets))):
        if (output/"pause.request").exists():
            break
        target = targets[i]
        case, row = cases[target["case"]], rows[target["candidate"]]
        analysis = study.analyze_case(case)
        if row["target"] == "cuda":
            if monitor.reason:
                raise ValueError(monitor.reason)
            monitor.reset()
            monitor.sample()
            if not monitor.samples:
                raise ValueError("Cannot measure GPU memory")
        hw = core.hardware()
        blocker = study.reason(row, analysis, hw, config["profiles"])
        if blocker:
            print(f"Deferred target {i+1} until a later batch ({blocker})")
            break
        if (output/"pause.request").exists():
            break
        path = output/"results"/f"{i:04}.json"
        if path.exists():
            raise ValueError("Refusing to overwrite a result")
        # Leave the marker for manual review if execution or persistence is interrupted.
        marker = output/"inflight.json"
        cp.save(marker, target)
        trial = study.attempt(row, analysis, case, hw, config["profiles"], monitor, core.execute)
        cp.save(path, dict(plan=signature, target=target, trial=trial))
        digests.append(cp.digest(path))
        cp.save(output/"digests.json", digests)
        marker.unlink()
        print(f"{i+1}/{len(targets)} {row['id']} {trial.get('error', 'saved')}", flush=True)
        if "error" in trial or trial.get("vram_warning") or trial.get("vram_read_errors"):
            break


def run(action, run_id, limit=None):
    output = core.LOCAL/"reduced"/run_id
    lock = output/"running.lock"
    request = output/"pause.request"
    if action == "pause":
        if not lock.exists():
            raise ValueError("No batch running")
        request.touch()
        print("Pause requested. Wait for the batch process to exit.")
        return
    if action == "plan":
        prepare(run_id, output)
    if action == "collect":
        if type(limit) is not int or not 1 <= limit <= 16:
            raise ValueError("Specify --limit between 1 and 16")
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        try:
            if (core.LOCAL/"checkpoints"/run_id/"running.lock").exists():
                raise ValueError("Primary study is locked")
            if (output/"inflight.json").exists():
                raise ValueError("Interrupted target requires review")
            config, _, plan, results = load(output)
            if len(results) == len(plan["targets"]):
                raise ValueError("No pending targets")
            cp.check_inventory(config)
            with vram.Monitor() as monitor:
                collect(output, config, plan, len(results), limit, monitor)
        finally:
            request.unlink(missing_ok=True)
            lock.unlink()
    if lock.exists() or (output/"inflight.json").exists():
        raise ValueError("Batch running or interrupted")
    summary = report(*load(output))
    cp.save(output/"coverage.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("splits", "unresolved")}, indent=2))
    print(output/"coverage.json")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "report", "collect", "pause"))
    parser.add_argument("run_id", type=int)
    parser.add_argument("--limit", type=int, help="Required for physical collection (1-16)")
    args = parser.parse_args()
    if args.action != "collect" and args.limit is not None:
        parser.error("--limit is only for collect")
    try:
        run(args.action, str(args.run_id), args.limit)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
