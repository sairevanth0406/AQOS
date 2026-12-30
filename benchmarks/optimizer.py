"""Offline, explainable ranking over previously admitted candidates only."""
import math
from statistics import median

from aqos import core

# Research settings, not learned or validated coefficients.
PROFILES = {"balanced": (1., .25), "quality": (1.5, .1), "latency": (.7, .65)}


def residence(events, current, rows):
    """Summarize paired microprobes for an explicit same-host scenario."""
    row = next((r for r in rows if r["id"] == current), None)
    if row is None:
        raise ValueError("Resident candidate missing from manifest")
    samples = [e for e in events if e["candidate"] == current]
    if len(samples) < 2 or {e["order"] for e in samples} != {0, 1}:
        raise ValueError("Need both prompt orders")
    for e in samples:
        if (e.get("skipped") or e.get("error") or e["digest"] != row["sha256"]
                or not core.valid_peak(e["warm_s"]) or not core.valid_peak(e["cold_s"])
                or not core.valid_peak(e["release_s"])):
            raise ValueError("Incomplete or mismatched switching probes")
    if len({e["runtime"] for e in samples}) != 1:
        raise ValueError("Mixed runtime versions")
    return dict(current=current, release_s=median(e["release_s"] for e in samples),
                saved_s=median(e["cold_s"]-e["warm_s"] for e in samples))


def decide(group, rows, estimates, profile="balanced", resident=None):
    quality_weight, latency_weight = PROFILES[profile]
    hw = group["hardware"]
    available = core.budget(hw, group["cap"])
    allowed = group["heuristic"]
    eligible = []
    for row in rows:
        if row["id"] not in allowed or row["ram_mb"] > available:
            continue
        gpu_fraction = 0.
        if row.get("target") == "cuda":
            devices = hw.get("gpu") or []
            needed = row.get("estimated_vram_mb")
            if len(devices) != 1 or not core.valid_peak(needed):
                continue
            gpu = devices[0]
            if gpu["free_mb"] < needed + 512 or gpu["utilization_pct"] >= 80:
                continue
            gpu_fraction = needed / (gpu["free_mb"] - 512)
        eligible.append((row,gpu_fraction))
    baseline = [key for key in allowed if any(r["id"] == key for r,_ in eligible)]
    if not baseline:
        return dict(selected=None, reason="infeasible", ranking=[])
    pressure = 1 - min(1., available / hw["total_mb"])
    options = []
    for row, gpu_fraction in eligible:
        key = row["id"]
        pred = estimates.get(key, {})
        if (not all(type(pred.get(k)) in (int,float) and math.isfinite(pred[k])
                    for k in ("quality","failure","elapsed_s","peak_mb"))
                or not 0 <= pred["quality"] <= 1 or not 0 <= pred["failure"] <= 1
                or min(pred["elapsed_s"],pred["peak_mb"]) <= 0):
            return dict(selected=baseline[0], reason="heuristic fallback", ranking=[])
        seconds = pred["elapsed_s"]
        if resident:
            # Cold estimates already include the destination load.
            if key == resident["current"]:
                seconds = max(0., seconds - resident["saved_s"])
            else:
                seconds += resident["release_s"]
        memory = max(gpu_fraction,min(1., pred["peak_mb"]/available))
        terms = dict(quality=quality_weight*pred["quality"],
                     latency=-latency_weight*seconds/(seconds+10),
                     memory=-(.1+.2*pressure)*memory, risk=-pred["failure"])
        options.append(dict(id=key, terms=terms, seconds=seconds, utility=sum(terms.values())))
    options.sort(key=lambda o:(-o["utility"],baseline.index(o["id"])))
    return dict(selected=options[0]["id"], reason=profile, ranking=options)


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Resident sensitivity analysis on a paired replay")
    parser.add_argument("run", type=Path)
    parser.add_argument("events", type=Path)
    parser.add_argument("--current", required=True)
    args = parser.parse_args()

    def read(path):
        return json.loads(path.read_text(encoding="utf8"))

    rows = read(args.run/"inputs.json")["rows"]
    replay = read(args.run/"predictor_report.json")
    if replay["bank"] != core.signature(rows):
        parser.error("Replay inventory mismatch")
    events = [json.loads(line) for line in args.events.read_text(encoding="utf8").splitlines()]
    scenario = residence(events, args.current, rows)
    groups = {(g["id"],g["repeat"],g["cap"]):g for g in
              map(json.loads,(args.run/"trials.jsonl").read_text(encoding="utf8").splitlines())}
    comparisons = []
    for choice in replay["choices"]:
        group = groups[choice["case"],choice["repeat"],choice["cap"]]
        if group["split"] != "validation" or args.current not in group["heuristic"]:
            continue
        estimates = {item["id"]:item["estimates"] for item in choice["candidates"]}
        comparisons.append(dict(case=group["id"], repeat=group["repeat"],
                                cold=decide(group,rows,estimates),
                                scenario=decide(group,rows,estimates,resident=scenario)))
    if not comparisons:
        parser.error("No eligible validation groups")
    out = args.run/"residence_scenario.json"
    out.write_text(json.dumps(dict(mode="hypothetical fixed resident", assumptions=scenario,
                                   comparisons=comparisons),indent=2,allow_nan=False),encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
