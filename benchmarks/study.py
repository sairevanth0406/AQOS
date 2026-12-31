"""Paired CPU and CUDA study. No automatic downloads, fallback or promotion."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import time
import psutil

from aqos import core
from aqos import devices
from benchmarks import evaluation
from benchmarks import experiment
from aqos import vram


SCHEMA = "aqos-pilot-2"
DEFAULTS = ("f16","q8","q4","smollm2-360m-q4","smollm2-360m-q8")


EXPANDED = (*DEFAULTS, "qwen25-15b-q4", "smollm2-1.7b-q4", "smollm2-1.7b-q8")


def feature_family(row):
    # Keep the pinned registry identity intact. Size already has its own feature.
    return "Qwen2.5" if row["family"] == "Qwen2.5-0.5B-Instruct" else row["family"]


def verify_development(cases, lock, scorer):
    """Pin the ordered development records, including keys, histories and budgets."""
    payload = json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if (lock["schema"] != SCHEMA or digest != lock["development_sha256"]
            or hashlib.sha256(scorer.encode()).hexdigest() != lock["evaluation_sha256_lf"]
            or Counter(c["split"] for c in cases) != lock["splits"]
            or any(c["limit"] != lock["limits"][c["task"]] for c in cases)):
        raise ValueError("Frozen development cases, scorer or budgets changed")
    return dict(version=lock["version"], development_sha256=digest,
                evaluation_sha256_lf=lock["evaluation_sha256_lf"])


def candidates(rows, ids, targets, profiles):
    indexed = {r["id"]:r for r in rows}
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate variant in --variants")
    missing = set(ids)-indexed.keys()
    if missing:
        raise ValueError("Not installed: "+", ".join(sorted(missing))+". Check --variants.")
    selected = [indexed[k] for k in ids]
    families = sorted({feature_family(r) for r in selected})
    formats = sorted({r["format"] for r in selected})
    return [dict(r, id=r["id"]+"@"+device, artifact_id=r["id"],
                 target=device, feature_family=feature_family(r), family_vocab=families, format_vocab=formats,
                 estimated_vram_mb=profiles.get(r["id"],{}).get("vram_mb")
                 if device=="cuda" else 0)
            for r in selected for device in targets]


def artifact(candidate):
    return dict(candidate,id=candidate["artifact_id"])


def reason(candidate, analysis, hw, profiles):
    row = artifact(candidate)
    if not row["ready"]:
        return row.get("state","unverified artifact")
    if not core.feasible(row,analysis,hw):
        return "context or host budget"
    if candidate["target"]=="cuda" and not devices.candidate(row,hw,profiles):
        return "CUDA profile, load or capacity"
    return None


def attempt(candidate,analysis,case,hw,profiles,monitor,execute):
    row, target = artifact(candidate), candidate["target"]
    skip = reason(candidate,analysis,hw,profiles)
    result = dict(requested_device=target, launch=hw, score=-1,quality=0)
    if skip:
        return dict(result,skipped=True,error=skip)
    monitor.reset()
    gpu = target == "cuda"
    if gpu:
        monitor.sample()
    start = time.perf_counter()
    pid = None
    try:
        measured = execute(row,analysis,gpu_python=devices.PYTHON if gpu else None,
                           sample=monitor.sample if gpu else None)
        core.verify_generation(row,measured)
        pid = measured.pop("worker_pid",None)
        expected = profiles[row["id"]]["runtime"] if gpu else row["identity"]["runtime"]
        if measured.get("device") != target or measured.get("runtime_version") != expected:
            raise core.WorkerFailure("Device or runtime mismatch")
        if not all(core.valid_peak(measured.get(k)) for k in
                   ("elapsed_s","peak_mb","content_tokens","tokens_s","first_s")):
            raise core.WorkerFailure("Incomplete measurements")
        grades = evaluation.assess(case, measured.pop("answer"), measured.get("truncated"))
        result.update(measured)
        result.update(grades)
        result["score"] = experiment.score(grades["quality"],measured["elapsed_s"],measured["peak_mb"])
    except core.WorkerFailure as exc:
        if str(exc)=="Worker cleanup failed":
            raise
        result.update(error=str(exc))
    except (OSError,ValueError,RuntimeError,psutil.Error) as exc:
        result.update(error=type(exc).__name__)
    if gpu:
        result.update(monitor.report(pid))
    result["attempt_s"] = time.perf_counter()-start
    return result


def analyze_case(case):
    return core.analyze(case["prompt"],case["context"],case["limit"],case["difficulty"],
                        history=case.get("history", []))


def admitted(rows, a, hw, profiles):
    eligible = [r for r in rows if not reason(r,a,hw,profiles)]
    # Match the existing heuristic's device preference within a variant.
    order = core.rank(eligible,a,hw)
    priority = {r["artifact_id"]:n for n,r in reversed(list(enumerate(order)))}
    order.sort(key=lambda r:(priority[r["artifact_id"]],r["target"]!="cuda"))
    return order


def schedule(rows, cases, repeats, seed):
    """Recreate every shuffle, including those for already recorded groups."""
    rng = random.Random(seed)
    workload = [(c,i) for c in cases if c["split"]!="test" for i in range(repeats)]
    rng.shuffle(workload)
    result = []
    for case, repeat in workload:
        shuffled = list(rows)
        rng.shuffle(shuffled)
        result.append((case, repeat, shuffled))
    return result


def collect(rows,cases,repeats,folder,profiles,monitor,probe=core.hardware,
            execute=core.execute,seed=42, *, completed=0, pause_requested=None):
    workload = schedule(rows, cases, repeats, seed)
    for index,(case,i,shuffled) in enumerate(workload[completed:],completed+1):
        if pause_requested and pause_requested():
            return index - 1
        a = analyze_case(case)
        hw = probe()
        order = admitted(rows,a,hw,profiles)
        group = dict(schema=SCHEMA,id=case["id"],group_id=case["group_id"],
                     repeat=i,split=case["split"],task=case["task"],
                     inferred_task=a["task"], metric=evaluation.METRICS[case["task"]],
                     cap=None, hardware=hw,x=core.features(a,hw),signals=a["signals"],
                     heuristic=[r["id"] for r in order],trials={})
        for candidate in shuffled:
            key = candidate["id"]
            if key not in group["heuristic"]:
                trial = dict(skipped=True,score=-1,quality=0,
                             requested_device=candidate["target"],error=reason(candidate,a,hw,profiles))
            else:
                trial = attempt(candidate,a,case,probe(),profiles,monitor,execute)
            group["trials"][key] = trial
            core.log(folder/"attempts.jsonl",dict(schema=SCHEMA,case=case["id"],repeat=i,candidate=key, budget=case["limit"],**trial))
        core.log(folder/"trials.jsonl",group)
        print(f"{index}/{len(workload)} {case['id']}",flush=True)
    return len(workload)


def report(groups,rows):
    data = {}
    for row in rows:
        trials = [g["trials"][row["id"]] for g in groups]
        valid = [t for t in trials if "error" not in t]
        skipped = sum(bool(t.get("skipped")) for t in trials)
        stats = dict(success=len(valid),skipped=skipped,failed=len(trials)-skipped-len(valid),
                     reasons=dict(Counter(t["error"] for t in trials if "error" in t)))
        stats.update(truncated=sum(t.get("truncated") is True for t in valid),
                     unknown_finish=sum(t.get("truncated") is None for t in valid),
                     wrapped_matches=sum(t.get("scoring_method")=="wrapped" for t in valid))
        for field in ("elapsed_s","first_s","tokens_s","quality","strict_quality","peak_mb","gpu_peak_used_mb",
                      "gpu_delta_mb","worker_vram_peak_mb"):
            values = sorted(t[field] for t in valid if t.get(field) is not None)
            if values:
                stats[field] = dict(n=len(values),mean=statistics.mean(values),
                                    median=statistics.median(values),
                                    p95=values[(95*len(values)-1)//100],maximum=max(values))
        data[row["id"]] = stats
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices",choices=["cpu","cuda","both"],default="cpu")
    inventory = parser.add_mutually_exclusive_group()
    inventory.add_argument("--variants", nargs="+", default=DEFAULTS)
    inventory.add_argument("--expanded", dest="variants", action="store_const",
                           const=EXPANDED, help="Use the eight C12.4b variants")
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--plan",action="store_true",help="Preflight only, without launching workers")
    parser.add_argument("--smoke",action="store_true",help="One training prompt per candidate")
    parser.add_argument("--cases",nargs="+",help="Diagnostic subset of unsealed case IDs")
    parser.add_argument("--dataset",choices=("pilot","candidate"),default="pilot")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Repeats must be positive")
    targets = ["cpu","cuda"] if args.devices=="both" else [args.devices]
    profiles = devices.profiles()
    case_path = Path("data/candidate_cases.json" if args.dataset=="candidate" else "pilot_cases.json")
    cases = evaluation.cases(case_path)
    freeze = {}
    if args.dataset == "candidate":
        lock = json.loads(Path("data/development_lock.json").read_text(encoding="utf8"))
        scorer = Path(evaluation.__file__).read_text(encoding="utf8")
        try:
            freeze = verify_development(cases, lock, scorer)
        except ValueError as exc:
            parser.error(str(exc))
    if args.cases:
        cases = [c for c in cases if c["id"] in args.cases]
        if args.smoke or len(cases)!=len(args.cases):
            parser.error("Choose unique available cases without --smoke")
    if args.smoke:
        cases = [next(c for c in cases if c["split"]=="train")]
        args.repeats = 1
    try:
        rows = candidates(core.bank(),args.variants,targets,profiles)
    except ValueError as exc:
        parser.error(str(exc))
    count = len(rows)*len(cases)*args.repeats
    hw = core.hardware()
    available = core.budget(hw)
    print(f"{count} planned slots, {available} MiB host budget")
    blockers = []
    with vram.Monitor() as monitor:
        if "cuda" in targets and monitor.reason:
            blockers.append(monitor.reason)
        if "cuda" in targets and not monitor.reason:
            monitor.sample()
            if not monitor.samples:
                blockers.append("Cannot measure GPU memory")
        longest = max((analyze_case(c) for c in cases),
                      key=lambda a:a["required"])
        for r in rows:
            problem = reason(r,longest,hw,profiles)
            print(r["id"],problem or "eligible")
            if problem:
                blockers.append(r["id"])
        if blockers:
            parser.error("Preflight blocked: "+", ".join(blockers))
        if args.plan:
            return
        folder = core.LOCAL/"studies"/str(time.time_ns())
        folder.mkdir(parents=True)
        print(folder,flush=True)
        manifest = dict(schema=SCHEMA,rows=rows,cases=cases,seed=42,profiles=profiles,
                        repeats=args.repeats,planned=count,hardware=hw,
                        dataset=args.dataset, **freeze, case_hash=hashlib.sha256(case_path.read_bytes()).hexdigest())
        (folder/"inputs.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
        collect(rows,cases,args.repeats,folder,profiles,monitor)
    groups = [json.loads(line) for line in (folder/"trials.jsonl").read_text().splitlines()]
    summary = report(groups,rows)
    (folder/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    for key,s in summary.items():
        print(key,s["success"],"successful,",s["skipped"],"skipped,",s["failed"],"failed")
    for g in groups:
        for t in g["trials"].values():
            if t.get("vram_warning"):
                raise SystemExit("Incomplete GPU telemetry. Check NVML and inspect attempts.jsonl.")
    if any(s["success"]==0 or s["failed"] or s["skipped"] for s in summary.values()):
        raise SystemExit("Incomplete comparison. Inspect summary.json before interpreting results.")


if __name__ == "__main__":
    main()
