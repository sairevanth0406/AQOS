"""Offline C12.3d verifier. Never print private cases or run inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from benchmarks import evaluation
from benchmarks import review_audit
from benchmarks import study


def check(rows, public, lock):
    if len(rows) != 28 or Counter(r["task"] for r in rows) != {
            task: 4 for task in evaluation.METRICS}:
        raise ValueError("Expected four cases per task")
    for key in ("id", "group_id"):
        counts = Counter(r[key] for r in rows)
        if (not all(counts) or set(counts.values()) != {1 if key == "id" else 2}
                or set(counts).intersection(r[key] for r in public)):
            raise ValueError("Invalid or reused identifiers")
    groups = {}
    for r in rows:
        history = r["history"]
        if (r["split"] != "test" or r["limit"] != lock["limits"][r["task"]]
                or groups.setdefault(r["group_id"], r["task"]) != r["task"]
                or r["difficulty"] != 0 or not r["prompt"].strip()
                or not isinstance(r["context"], str) or not isinstance(history, list)
                or len(history) % 2 or any(m["role"] != ("user", "assistant")[i % 2]
                    or not m["content"].strip() for i, m in enumerate(history))):
            raise ValueError("Invalid private case structure")
        refs = r["references"]
        if (not isinstance(refs, list) or not refs or any(
                not ref.strip() or evaluation.strict_score(r, ref) < 0.999999 for ref in refs)):
            raise ValueError("Invalid reference")
    audit = review_audit.audit(rows, public)
    if (audit["shared_pilot_inputs"] or audit["repeated_inputs"]
            or audit["pilot_template_pairs"] or audit["largest_required"] > 4096):
        raise ValueError("Overlap or capacity check failed")
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return dict(sha256=hashlib.sha256(payload).hexdigest(), cases=len(rows),
                groups=len(groups), largest_required=audit["largest_required"],
                followups=sum(bool(r["history"]) for r in rows),
                long_contexts=sum(len(r["context"].encode()) >= 2000 for r in rows),
                public_cases_screened=len(public), template_matches=0, duplicate_inputs=0)


def verify(path):
    lock = json.loads(Path("data/development_lock.json").read_text(encoding="utf8"))
    candidate = Path("data/candidate_cases.json")
    freeze = study.verify_development(evaluation.cases(candidate), lock,
                                      Path(evaluation.__file__).read_text(encoding="utf8"))
    public = json.loads(candidate.read_text(encoding="utf8")) + evaluation.cases()
    return dict(**freeze, **check(json.loads(path.read_text(encoding="utf8")), public, lock))


if __name__ == "__main__":
    try:
        actual = verify(Path("local/holdout/c123d.json"))
        expected = json.loads(Path("data/holdout_receipt.json").read_text(encoding="utf8"))
        if actual != expected:
            raise ValueError()
    except Exception:
        raise SystemExit("Holdout unavailable, invalid or different from receipt") from None
    print("Private holdout verified. No inference performed.")
