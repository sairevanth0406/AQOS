"""Real Windows-compatible worker probes with labeled artificial constraints."""
import time
from aqos import core

SMALL = "smollm2-360m-instruct"
SMALL_Q4 = "smollm2-360m-q4"


def main():
    folder = core.LOCAL/"pilots"/str(time.time_ns())
    rows = core.bank()
    ids = {"q4", "q8", "f16", SMALL_Q4, "smollm2-360m-q8"}
    rows = [r for r in rows if r["ready"] and r["id"] in ids]
    if len(rows) != len(ids):
        raise RuntimeError("Install all five catalog variants and run python -m benchmarks.pilot first")
    request = dict(prompt="What is 2 + 2? Answer with one number.", limit=12, difficulty=1)
    for name, first, final, status in [
        ("baseline", "q4", "q4", "verified"),
        ("preference", SMALL_Q4, SMALL_Q4, "verified"),
        ("simulated_ram_drop", "q4", SMALL_Q4, "skipped"),
        ("forced_timeout", "q4", SMALL_Q4, "failed"),
        ("simulated_exhaustion", "q4", None, "skipped"),
    ]:
        calls = 0

        def probe():
            nonlocal calls
            calls += 1
            hw = core.hardware()
            if calls > 1 and name.startswith("simulated"):
                cap = 900 if name == "simulated_ram_drop" else 0
                hw["free_mb"] = min(hw["free_mb"], cap + core.HOST_RESERVE_MB)
            return hw

        def execute(row, analysis):
            forced = name == "forced_timeout" and row["id"] == "q4"
            return core.execute(row, analysis, timeout=0.1 if forced else 180)

        query = dict(request, preferred_model=SMALL if name == "preference" else None)
        # Keep artificial constraints out of production request logs.
        result = core.route(query, registry=lambda:rows, probe=probe, run=execute,
                            trace_path=folder/"requests.jsonl")
        answer = result.pop("answer", "")
        core.log(folder/"crosscheck.jsonl", dict(scenario=name, **result))
        attempts = result["attempts"]
        if (result["initial_choice"] != first or result.get("selected") != final
                or not attempts or attempts[0]["status"] != status
                or len({x["id"] for x in attempts}) != len(attempts)):
            raise RuntimeError(f"Unexpected routing in {name}: {attempts}")
        if final:
            expected = next(r for r in rows if r["id"] == final)
            core.verify_generation(expected, dict(result["metrics"], answer=answer))
            if result["crossed_model"] != (first != final):
                raise RuntimeError("Unexpected model transition")
        elif answer or "error" not in result or len(attempts) != len(rows) or any(
                x["status"] != "skipped" for x in attempts):
            raise RuntimeError("Exhaustion returned an unexpected result")
        if name == "forced_timeout" and attempts[0]["error"] != "Timeout":
            raise RuntimeError("Timeout not observed")
        print(name, first, "->", final, status)
    print("Evidence:", folder)


if __name__ == "__main__":
    main()
