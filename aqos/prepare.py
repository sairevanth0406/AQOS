"""Check every registered local model separately before a full experiment."""
import importlib.util
import time
import json
from aqos.artifacts import checksum
from aqos import core as c

def calibrate(selected=None, progress=print):
    hw = c.hardware()
    c.log(c.LOCAL/"hardware.jsonl",hw)
    print("Hardware",hw)
    runtime = importlib.util.find_spec("llama_cpp") is not None
    if not runtime:
        print("Missing runtime. Install llama-cpp-python.")
    rows = c.bank(preflight=True)
    if selected is not None and (not selected or not set(selected) <= {r["id"] for r in rows}):
        progress("Select installed variant IDs for CPU calibration")
        return False
    failed = False
    a = c.analyze("What is 2 + 2? Answer with one number.",limit=8)
    longer = c.analyze("What is 2 + 2? Answer with one number.",
                       context="The project uses local CPU inference. " * 80, limit=8)
    approved = {}
    if selected is not None and (c.LOCAL/"approved.json").exists():
        approved = json.loads((c.LOCAL/"approved.json").read_text(encoding="utf8"))
    for row in rows:
        if selected is not None and row["id"] not in selected:
            continue
        approved.pop(row["id"], None)
        progress("Calibrating " + row["id"])
        event = {"id":row["id"],"timestamp":time.time()}
        if not row["ready"]:
            event["error"] = "Missing or invalid GGUF at "+row["file"]
        else:
            try:
                if checksum(row["file"]) != row["sha256"]:
                    raise ValueError("Artifact hash mismatch")
                if not runtime:
                    raise RuntimeError("Missing runtime")
                peaks = []
                checks = []
                for case in (a, longer):
                    if not c.feasible(row, case, c.hardware()):
                        raise RuntimeError("Insufficient resources")
                    result = c.execute(row, case)
                    if not c.valid_peak(result["peak_mb"]) or result.get("first_s") is None:
                        raise RuntimeError("Incomplete measurements")
                    peaks.append(result["peak_mb"])
                    checks.append(result["answer"].strip() == "4")
                    row["ram_mb"] = c.calibrated_ram(row["ram_mb"], peaks[-1])
                    event.update(result)
                event.update(profile=c.PROFILE, peaks_mb=peaks, peak_mb=max(peaks),
                             exact_answer_checks=checks)
                if c.identity(row) != row["identity"]:
                    raise RuntimeError("Model changed during validation")
                approved[row["id"]] = dict(identity=row["identity"], profile=c.PROFILE,
                    peak_mb=max(peaks), peaks_mb=peaks, exact_answer_checks=checks,
                    chat_format=event["chat_format"],
                    template_sha256=event["template_sha256"], architecture=event["architecture"],
                    trained_context=event["trained_context"])
            except (ValueError,RuntimeError,OSError) as exc:
                event["error"] = str(exc)
        failed |= "error" in event
        print(event)
        c.log(c.LOCAL/"validation.jsonl",event)
    tmp = c.LOCAL / "approved.tmp"
    tmp.write_text(json.dumps(approved,indent=2),encoding="utf8")
    tmp.replace(c.LOCAL/"approved.json")
    return not failed

if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", help="Only calibrate these installed IDs")
    raise SystemExit(int(not calibrate(parser.parse_args().variants)))
