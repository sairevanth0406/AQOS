"""Check every registered local model separately before a full experiment."""
import importlib.util
import time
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
    for row in c.bank():
        event = {"id":row["id"],"timestamp":time.time()}
        if not row["ready"]:
            event["error"] = "Missing or invalid GGUF at "+row["file"]
        elif not runtime:
            event["error"] = "Missing runtime"
        elif not c.feasible(row,a,c.hardware()):
            event["error"] = "Insufficient resources"
        else:
            try:
                event.update(c.execute(row,a))
            except (ValueError,RuntimeError,OSError) as exc:
                event["error"] = str(exc)
        failed |= "error" in event
        print(event)
        c.log(c.LOCAL/"validation.jsonl",event)
    raise SystemExit(int(failed))

if __name__=="__main__":
    main()
