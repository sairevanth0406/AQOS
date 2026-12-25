"""Check every registered local model separately before a full experiment."""
import importlib.util
import time
import json
from artifacts import checksum
import core as c

def main():
    hw = c.hardware()
    c.log(c.LOCAL/"hardware.jsonl",hw)
    print("Hardware",hw)
    runtime = importlib.util.find_spec("llama_cpp") is not None
    if not runtime:
        print("Missing runtime. Install llama-cpp-python.")
    failed = False
    a = c.analyze("What is 2 + 2? Answer with one number.",limit=8)
    approved = {}
    for row in c.bank(preflight=True):
        event = {"id":row["id"],"timestamp":time.time()}
        if not row["ready"]:
            event["error"] = "Missing or invalid GGUF at "+row["file"]
        else:
            try:
                if checksum(row["file"]) != row["sha256"]:
                    raise ValueError("Artifact hash mismatch")
                if not runtime:
                    raise RuntimeError("Missing runtime")
                if not c.feasible(row,a,c.hardware()):
                    raise RuntimeError("Insufficient resources")
                event.update(c.execute(row,a))
                if event["peak_mb"] <= 0 or event.get("first_s") is None:
                    raise RuntimeError("Incomplete measurements")
                if c.identity(row) != row["identity"]:
                    raise RuntimeError("Model changed during validation")
                approved[row["id"]] = dict(identity=row["identity"], peak_mb=event["peak_mb"])
            except (ValueError,RuntimeError,OSError) as exc:
                event["error"] = str(exc)
        failed |= "error" in event
        print(event)
        c.log(c.LOCAL/"validation.jsonl",event)
    tmp = c.LOCAL / "approved.tmp"
    tmp.write_text(json.dumps(approved,indent=2),encoding="utf8")
    tmp.replace(c.LOCAL/"approved.json")
    raise SystemExit(int(failed))

if __name__=="__main__":
    main()
