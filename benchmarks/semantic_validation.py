"""Read-only C12.7f preflight. This module has no inference or collection mode."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from benchmarks import semantic

ROOT = Path(__file__).resolve().parents[1]
BANK = "data/semantic_validation.json"
LOCK = "data/semantic_validation_lock.json"
FILES = ("benchmarks/semantic.py", "benchmarks/evaluation.py", "benchmarks/semantic_validation.py",
         BANK, "docs/SEMANTIC_REVIEW.md")
CANDIDATES = ("qwen25-15b-q4@cuda", "smollm2-1.7b-q4@cuda")
TASKS = ("code", "context", "math", "reasoning")


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def digest(text):
    return hashlib.sha256(text.replace("\r\n", "\n").encode("utf8")).hexdigest()


def schedule(cases):
    """Pair on identical inputs. Balance task, history and first model across six batches."""
    slots = []
    by_id = {c["id"]: c for c in cases}
    for batch in range(6):
        for j, task in enumerate(TASKS):
            i = (batch + 3 * (j % 2)) % 6
            case = by_id[f"sv1-{task}-{i+1}"]
            forward = (i in (0, 3, 4)) != (j >= 2)
            order = CANDIDATES if forward else CANDIDATES[::-1]
            slots.extend({"case": case["id"], "candidate": model} for model in order)
    return slots


def fingerprint(case):
    parts = [m["content"] for m in case.get("history", []) if m["role"] == "user"]
    return " ".join(" ".join([*parts, case["context"], case["prompt"]]).casefold().split())


def validate(cases, previous, limits):
    if len(cases) != 24 or len({c["group_id"] for c in cases}) != 24:
        raise ValueError("Expected 24 distinct problems")
    ids = {f"sv1-{task}-{i}" for task in TASKS for i in range(1, 7)}
    if {c["id"] for c in cases} != ids:
        raise ValueError("Unexpected case IDs")
    seen = {fingerprint(c) for c in previous}
    groups = {c["group_id"] for c in previous}
    balance = Counter()
    for c in cases:
        task, history = c["task"], c["history"]
        if (c["split"] != "train" or task not in TASKS or c["group_id"] in groups
                or not c["id"].startswith(f"sv1-{task}-") or not c["prompt"].strip()
                or bool(c["context"].strip()) != (task == "context")
                or c["limit"] != limits[task] or c["difficulty"] != 0):
            raise ValueError(f"Invalid training case {c['id']}")
        if history and ([m["role"] for m in history] != ["user", "assistant"]
                        or not history[0]["content"].strip() or history[1]["content"] != "Understood."):
            raise ValueError("Invalid dialogue")
        key = fingerprint(c)
        if key in seen:
            raise ValueError("Duplicate input")
        seen.add(key)
        balance[task, bool(history), c["style"]] += 1
        refs = c["references"]
        if (len(refs) != 1 or semantic.assess(c, refs[0], "stop")["verdict"] != "correct"
                or (task == "context" and c["context"].count(refs[0]) != 1)):
            raise ValueError(f"Invalid key for {c['id']}")
    expected = {(task, history, style): n for task in TASKS for history in (False, True)
                for style, n in (("bare", 2), ("explain", 1))}
    if balance != expected:
        raise ValueError("Task, style or history imbalance")


def verify():
    lock = read(LOCK)
    hashes = {name: digest((ROOT / name).read_text(encoding="utf8")) for name in FILES}
    if lock["sha256_lf"] != hashes or lock["metric"] != semantic.VERSION:
        raise ValueError("Metric, scorer, plan, cases or review protocol changed")
    development = read("data/development_lock.json")
    cases = read(BANK)
    prior = [c for c in read("data/candidate_cases.json") if c["split"] != "test"]
    payload = json.dumps(prior, sort_keys=True, separators=(",", ":"))
    if (digest(payload) != development["development_sha256"]
            or lock["development_sha256"] != development["development_sha256"]
            or hashes["benchmarks/evaluation.py"] != development["evaluation_sha256_lf"]):
        raise ValueError("Development baseline changed")
    validate(cases, prior + read("pilot_cases.json"), development["limits"])
    slots = schedule(cases)
    if (lock["candidates"] != list(CANDIDATES) or lock["slots"] != len(slots)
            or lock["schedule_sha256"] != digest(json.dumps(slots, sort_keys=True, separators=(",", ":")))):
        raise ValueError("Unexpected execution plan")
    return slots


if __name__ == "__main__":
    plan = verify()
    print(f"{semantic.VERSION}: 24 cases, {len(plan)} planned slots. Offline checks passed.")
