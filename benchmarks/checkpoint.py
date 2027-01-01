"""Verify, resume or request a clean pause of a checkpointed C12.7 study."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from aqos import artifacts, core, devices, vram
from benchmarks import compare, evaluation, expanded_audit as audit, study

FILES = ("inputs.json", "trials.jsonl", "attempts.jsonl")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path):
    with path.open(encoding="utf8") as stream:
        for line in stream:
            if not line.endswith("\n"):
                raise ValueError(f"Unfinished record in {path}")
            yield json.loads(line)


def snapshot(folder, config):
    plans = [[c["id"], i, [r["id"] for r in rows]] for c, i, rows in
             study.schedule(config["rows"], config["cases"], config["repeats"], config["seed"])]
    groups = list(records(folder/"trials.jsonl"))
    attempts = list(records(folder/"attempts.jsonl"))
    prefix = plans[:len(groups)]
    if [[g["id"], g["repeat"], list(g["trials"])] for g in groups] != prefix:
        raise ValueError("Unexpected group or trial order")
    if [(a["case"], a["repeat"], a["candidate"]) for a in attempts] != [
            (case, i, key) for case, i, keys in prefix for key in keys]:
        raise ValueError("Partial group or unexpected attempt order")
    compare.validate_records(config, groups)
    audit.validate_slots(dict(config, planned=len(attempts)), groups, attempts)
    state = dict(run=folder.name, groups=len(groups), slots=len(attempts),
                 skipped=sum(bool(t.get("skipped")) for t in attempts),
                 next_group=plans[len(groups)] if len(groups) < len(plans) else None,
                 schedule_sha256=core.signature(plans),
                 files={name: digest(folder/name) for name in FILES})
    return state, groups


def check_manifest(config):
    path = Path("data/candidate_cases.json")
    cases = evaluation.cases(path)
    freeze = study.verify_development(cases,
                                      audit.read(Path("data/development_lock.json")),
                                      Path(evaluation.__file__).read_text(encoding="utf8"))
    expected = dict(schema=study.SCHEMA, dataset="candidate", planned=6720, repeats=3,
                    seed=42, case_hash=digest(path), cases=cases, **freeze)
    if any(config[k] != v for k, v in expected.items()):
        raise ValueError("C12.7 manifest or development data changed")

    expected_ids = [key+"@"+device for key in study.EXPANDED for device in ("cpu", "cuda")]
    if [r["id"] for r in config["rows"]] != expected_ids or any(
            r["id"] != r["artifact_id"]+"@"+r["target"] for r in config["rows"]):
        raise ValueError("Unexpected expanded inventory")


def check_inventory(config):
    check_manifest(config)
    profiles = devices.profiles()
    rows = study.candidates(core.bank(), study.EXPANDED, ["cpu", "cuda"], profiles)
    if rows != config["rows"] or profiles != config["profiles"]:
        raise ValueError("Model inventory, runtime or calibration changed")
    for row in rows:
        if row["target"] == "cpu" and artifacts.checksum(row["file"]) != row["sha256"]:
            raise ValueError("Model checksum mismatch for " + row["id"])


def save(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("x", encoding="utf8") as stream:
        json.dump(data, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def seal(folder, checkpoint, config, completed):
    for name in FILES:
        with (folder/name).open("r+b") as stream:
            os.fsync(stream.fileno())
    state, _ = snapshot(folder, config)
    if state["groups"] != completed or state["next_group"] is None:
        raise ValueError("Unexpected pause boundary")
    save(checkpoint/"paused.json", state)
    if audit.read(checkpoint/"paused.json") != state:
        raise ValueError("Checkpoint readback failed")
    return state


def verify(folder, checkpoint):
    saved = audit.read(checkpoint/"paused.json")
    config = audit.read(folder/"inputs.json")
    state, _ = snapshot(folder, config)
    if state != saved or not state["next_group"] or (folder/"summary.json").exists():
        raise ValueError("Changed or finished study. Preserve logs for review.")
    check_inventory(config)
    print(f"Verified {state['groups']} groups, {state['slots']} slots, {state['skipped']} skips. "
          f"Next group {state['groups']+1} {state['next_group'][0]}", flush=True)
    return config, state


def probe():
    if os.name == "nt":
        battery = psutil.sensors_battery()
        if battery and battery.power_plugged:
            ctypes.windll.kernel32.SetThreadExecutionState(1)
    return core.hardware()


def finish(folder, config):
    state, groups = snapshot(folder, config)
    if state["next_group"] or state["slots"] != config["planned"]:
        raise ValueError("Cannot finalize a partial study")
    compare.validate(config, groups)
    save(folder/"summary.json", study.report(groups, config["rows"]))
    for module, arg, marker in (("expanded_audit", str(folder), folder.name),
                                ("retry_skipped", folder.name, folder.name+"-retry")):
        cmd = [sys.executable, "-B", "-u", "-m", "benchmarks."+module, arg]
        spec = Path("SPEC.md")
        if spec.exists() and spec.read_text(encoding="utf8").count(audit.marker(marker)) == 1:
            cmd.append("--update-spec")
        subprocess.run(cmd, check=True)


def resume(folder, checkpoint, request):
    config, state = verify(folder, checkpoint)
    rows, cases, profiles = config["rows"], config["cases"], config["profiles"]
    with vram.Monitor() as monitor:
        if not monitor.reason:
            monitor.sample()
        if monitor.reason or not monitor.samples:
            raise ValueError(monitor.reason or "Cannot measure GPU memory")
        hw = probe()
        longest = max(map(study.analyze_case, cases), key=lambda a: a["required"])
        blocked = [r["id"] for r in rows if study.reason(r, longest, hw, profiles)]
        if blocked:
            raise ValueError("Still paused. Preflight blocked for " + ", ".join(blocked))
        core.log(checkpoint/"events.jsonl", dict(event="resume", time=time.time(),
                                                groups=state["groups"], hardware=hw))
        done = study.collect(rows, cases, config["repeats"], folder, profiles, monitor,
                             probe=probe, seed=config["seed"], completed=state["groups"],
                             pause_requested=request.exists)
    if done * len(rows) == config["planned"]:
        finish(folder, config)
        return
    seal(folder, checkpoint, config, done)
    core.log(checkpoint/"events.jsonl", dict(event="pause", time=time.time(), groups=done))
    return done


def run(action, run_id):
    folder = core.LOCAL/"studies"/run_id
    checkpoint = core.LOCAL/"checkpoints"/run_id
    lock = checkpoint/"running.lock"
    request = checkpoint/"pause.request"
    if action == "pause":
        if not lock.exists() or (folder/"summary.json").exists():
            raise ValueError("No active primary collection")
        request.touch()
        print("Pause requested. Wait for the runner to confirm a safe pause before shutdown.")
    elif action == "verify":
        if lock.exists():
            raise ValueError("Run is locked")
        verify(folder, checkpoint)
    elif action == "resume":
        # Exclusive creation prevents two terminals appending to the same study.
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
        try:
            if (core.LOCAL/"reduced"/run_id/"running.lock").exists():
                raise ValueError("C12.7f is locked")
            done = resume(folder, checkpoint, request)
        finally:
            request.unlink(missing_ok=True)
            lock.unlink()
        if done is not None:
            print(f"Paused safely after group {done}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("verify", "pause", "resume"))
    parser.add_argument("run_id", type=int)
    args = parser.parse_args()
    try:
        run(args.action, str(args.run_id))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
