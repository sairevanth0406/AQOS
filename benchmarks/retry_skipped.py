"""C12.7b: one supplementary pass over explicitly skipped slots only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from aqos import core, devices, vram
from benchmarks import expanded_audit as audit, study


def select(attempts):
    pending = []
    seen = set()
    for item in attempts:
        key = (item["case"], item["repeat"], item["candidate"])
        if key in seen:
            raise ValueError("Duplicate source slot")
        seen.add(key)
        if item.get("skipped") is True:
            if not item.get("error") or "executed_id" in item or "elapsed_s" in item:
                raise ValueError("Ambiguous skip record")
            pending.append(item)
    return pending


def retry(item, case, row, profiles, monitor, hardware=core.hardware, execute=core.execute):
    if (item.get("skipped") is not True or item["candidate"] != row["id"]
            or item["requested_device"] != row["target"] or item["case"] != case["id"]
            or case["split"] not in ("train", "validation") or item["budget"] != case["limit"]):
        raise ValueError("Retry does not match original skip")
    analysis = study.analyze_case(case)
    hw = hardware()
    if row["target"] == "cuda" and monitor.reason:
        raise RuntimeError(monitor.reason)
    trial = study.attempt(row, analysis, case, hw, profiles, monitor, execute)
    return dict(case=case["id"], repeat=item["repeat"], candidate=row["id"],
                budget=case["limit"], schema=item["schema"], original_reason=item["error"], **trial)


def collect(config, pending, output, monitor, wait_seconds=600):
    cases = {r["id"]: r for r in config["cases"]}
    rows = {r["id"]: r for r in config["rows"]}
    results = []
    # Defer blocked starts together. Never send a launched request twice.
    deadline = None
    while pending:
        deferred = []
        for item in pending:
            trial = retry(item, cases[item["case"]], rows[item["candidate"]],
                          config["profiles"], monitor)
            if trial.get("skipped"):
                if deadline is None:
                    deadline = time.monotonic() + wait_seconds
                if time.monotonic() < deadline:
                    deferred.append(item)
                    continue
            core.log(output/"attempts.jsonl", trial)
            results.append(trial)
            print(len(results), trial["candidate"], trial.get("error", "success"), flush=True)
        pending = deferred
        if pending:
            time.sleep(10)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=int)
    parser.add_argument("--update-spec", action="store_true")
    args = parser.parse_args()
    run = str(args.run)
    source = core.LOCAL/"studies"/run
    output = core.LOCAL/"retries"/run
    expected = audit.read(source/"expanded_audit.json")
    if audit.audit(source) != expected:
        raise ValueError("Source audit mismatch")
    config = audit.read(source/"inputs.json")
    with (source/"attempts.jsonl").open(encoding="utf8") as stream:
        pending = select(json.loads(line) for line in stream)
    if len(pending) != expected["total"]["skipped"]:
        raise ValueError("Skip count mismatch")
    profiles = devices.profiles()
    current = study.candidates(core.bank(), study.EXPANDED, ["cpu", "cuda"], profiles)
    if current != config["rows"] or profiles != config["profiles"]:
        raise ValueError("Inventory or calibration changed")
    with vram.Monitor() as monitor:
        if monitor.reason and any(t["requested_device"] == "cuda" for t in pending):
            raise RuntimeError(monitor.reason)
        output.mkdir(parents=True, exist_ok=False)
        plan = dict(source=run, freeze=config["development_sha256"], schema=config["schema"],
                    slots=[{k: t[k] for k in ("case","repeat","candidate","budget","error")}
                           for t in pending])
        (output/"plan.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
        results = collect(config, pending, output, monitor)
    stats = audit.describe(results)
    original = expected["total"]["success"]
    coverage = original + stats["success"]
    report = dict(source=run, planned=config["planned"], original_success=original,
                  retries=stats, supplemented_success=coverage,
                  unresolved=config["planned"]-coverage,
                  requested_by_device=dict(Counter(t["requested_device"] for t in results)))
    (output/"coverage.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report), flush=True)
    if args.update_spec:
        audit.update(Path("SPEC.md"), run+"-retry",
                     f"Supplementary pass finished. Of {len(pending)} originally skipped slots, "
                     f"{stats['success']} succeeded, {stats['skipped']} remained blocked and "
                     f"{stats['failed']} failed. GPU telemetry warnings numbered {stats['warnings']}. "
                     f"Original coverage was {original}/6,720. Supplemented coverage was "
                     f"{coverage}/6,720. Review both separately before C13.")
    if report["unresolved"] or stats["warnings"] or stats["read_errors"]:
        raise SystemExit("Incomplete coverage or telemetry. Inspect coverage.json.")


if __name__ == "__main__":
    main()
