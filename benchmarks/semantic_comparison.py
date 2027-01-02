"""Step 5. Compare the frozen scorers only after the blind reviews have been sealed."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

from benchmarks import evaluation, semantic, semantic_collection as collection
from benchmarks import semantic_validation as frozen
from benchmarks.semantic_replay import summary

REVIEW_SHA256 = "fb2b5c3a709e04a4f922c83d5f5dc78b1765c6d1746fe9e527784a5d71140b69"
RESPONSES_SHA256 = "662e99dd4bd72cf43b8b82c61463b3f01d457f4aa34438b3aa299a3bcca320e6"
FIELDS = ("conclusion", "asserted", "format_followed", "explanation_issue")


def same_value(task, value, key):
    if task == "math":
        number = value.strip().replace("−", "-")
        return bool(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)", number)
                    and Decimal(number) == Decimal(key))
    return value == key


def verdict(case, judgment):
    if judgment["conclusion"] == "unresolved":
        return "unresolved"
    return "correct" if same_value(case["task"], judgment["asserted"], case["references"][0]) else "wrong"


def checked_json(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Changed review file {path.name}")
    return json.loads(data)


def load_panel(folder, who, records):
    def get(name):
        return collection.read(folder / f"{who}-{name}.json")

    for stage, names in (("prepared", ("private", "questions", "replies")),
                         ("stage1", ("solutions", "prepared-hashes")),
                         ("stage2", ("judgments", "stage1-hashes"))):
        manifest = get(stage + "-hashes")
        if set(manifest) != {f"{who}-{name}.json" for name in names}:
            raise ValueError("Incomplete panel manifest")
        for filename, expected in manifest.items():
            checked_json(folder / filename, expected)

    mapping = get("private")["mapping"]
    solutions = get("solutions")
    if set(mapping) != set(solutions) or sorted(mapping.values()) != list(range(len(records))):
        raise ValueError("Missing solutions or duplicate review targets")
    for name in ("questions", "replies", "judgments"):
        items = get(name)
        if len(items) != len(mapping) or {r["item"] for r in items} != set(mapping):
            raise ValueError("Review coverage mismatch")
    for item in get("questions"):
        original = records[mapping[item["item"]]]["input"]
        if item != dict(item=item["item"], **{k: original[k] for k in ("prompt", "history", "context")}):
            raise ValueError("Changed or unblinded question")
    for item in get("replies"):
        if item != dict(item=item["item"], answer=records[mapping[item["item"]]]["answer"]):
            raise ValueError("Changed or unblinded reply")

    judgments = {}
    for j in get("judgments"):
        item = j["item"]
        if (j["expected"] != solutions[item] or not j["reason"].strip()
                or j["conclusion"] not in ("clear", "unresolved")
                or (j["asserted"] is not None if j["conclusion"] == "unresolved"
                    else not isinstance(j["asserted"], str) or not j["asserted"].strip())
                or type(j["format_followed"]) is not bool or type(j["explanation_issue"]) is not bool):
            raise ValueError("Invalid judgment or changed solution")
        judgments[mapping[item]] = j
    return judgments


def differences(a, b):
    return [k for k in FIELDS if a[k] != b[k]]


def panel_labels(folder, records, cases):
    a, b = (load_panel(folder, who, records) for who in ("A", "B"))
    if set(a) != set(b) or set(a) != set(range(len(records))):
        raise ValueError("Both reviewers must cover all responses")
    if {r["item"] for r in a.values()} & {r["item"] for r in b.values()}:
        raise ValueError("Blind packets must use different IDs")
    for panel in (a, b):
        for i, j in panel.items():
            case = cases[i]
            if not same_value(case["task"], j["expected"], case["references"][0]):
                raise ValueError(f"Disputed key on {case['id']}, resolve before scoring")
    return a, b


def resolve(a, b):
    """Preserve both explanation flags. Never decide a scoring dispute by guessing."""
    labels = []
    for i in range(len(a)):
        if set(differences(a[i], b[i])) - {"explanation_issue"}:
            raise ValueError(f"Blind third-party adjudication required for response {i}")
        labels.append(dict(index=i, conclusion=a[i]["conclusion"], asserted=a[i]["asserted"],
                           format_followed=a[i]["format_followed"],
                           explanation_a=a[i]["explanation_issue"], explanation_b=b[i]["explanation_issue"]))
    return labels


def stats(rows):
    report = summary(rows)
    matrix = report["review_by_prediction"]
    report.update(reviewed={k: sum(v.values()) for k, v in matrix.items()},
                  false_accepts=matrix["wrong"]["correct"] + matrix["unresolved"]["correct"],
                  false_rejects=matrix["correct"]["wrong"],
                  missed_by_abstention=matrix["correct"]["abstain"],
                  unresolved_decided=matrix["unresolved"]["correct"] + matrix["unresolved"]["wrong"],
                  format_followed=sum(r["format_followed"] for r in rows),
                  explanation_flags_a=sum(r["explanation_a"] for r in rows),
                  explanation_flags_b=sum(r["explanation_b"] for r in rows),
                  explanation_both=sum(r["explanation_a"] and r["explanation_b"] for r in rows))
    return report


def paired(rows):
    pairs = defaultdict(dict)
    for r in rows:
        pairs[r["case"]][r["model"]] = r
    left, right = frozen.CANDIDATES
    if len(pairs) != 24 or any(set(p) != {left, right} for p in pairs.values()):
        raise ValueError("Incomplete paired comparison")
    counts = {}
    for field in ("review", "verdict", "strict", "credited", "format_followed"):
        results = Counter()
        for pair in pairs.values():
            x, y = pair[left][field], pair[right][field]
            if field in ("review", "verdict"):
                x, y = x == "correct", y == "correct"
            results["both" if x and y else "first_only" if x else "second_only" if y else "neither"] += 1
        counts[field] = {k: results[k] for k in ("both", "first_only", "second_only", "neither")}
    return dict(first=left, second=right, counts=counts)


def compare(directory, source):
    collection.audit(directory, source)
    folder = directory / "review"
    seal = checked_json(folder / "final-hashes.json", REVIEW_SHA256)
    for name in ("A-stage2-hashes.json", "B-stage2-hashes.json", "labels.json"):
        checked_json(folder / name, seal[name])
    slots = frozen.verify()
    manifest = checked_json(directory / "digests.json", RESPONSES_SHA256)
    records = [checked_json(directory / "responses" / name, manifest[name]) for name in sorted(manifest)]
    bank = {c["id"]: c for c in frozen.read(frozen.BANK)}
    cases = [bank[s["case"]] for s in slots]
    a, b = panel_labels(folder, records, cases)
    labels = checked_json(folder / "labels.json", seal["labels.json"])
    if len(labels) != len(records) or labels != resolve(a, b):
        raise ValueError("Labels differ from sealed decisions")
    rows = []
    for i, (label, record, case) in enumerate(zip(labels, records, cases)):
        trial, text = record["trial"], record["answer"]
        grades = evaluation.assess(case, text, trial["truncated"])
        result = semantic.assess(case, text, trial["finish_reason"])
        rows.append(dict(index=i, case=case["id"], task=case["task"], style=case["style"],
                         turn="history" if case["history"] else "direct",
                         model=slots[i]["candidate"], finish=trial["finish_reason"],
                         strict=bool(grades["strict_quality"]), credited=bool(grades["quality"]),
                         format_followed=label["format_followed"],
                         explanation_a=label["explanation_a"], explanation_b=label["explanation_b"],
                         review=verdict(case, label), reviewer_a=verdict(case, a[i]),
                         reviewer_b=verdict(case, b[i]), disputes=differences(a[i], b[i]), **result))
    agreement = {k: sum(a[i][k] == b[i][k] for i in a) for k in FIELDS}
    agreement["verdict"] = sum(r["reviewer_a"] == r["reviewer_b"] for r in rows)
    agreement["all_fields"] = sum(not r["disputes"] for r in rows)
    groups = {field: {key: stats([r for r in rows if r[field] == key])
                      for key in sorted({r[field] for r in rows})}
              for field in ("task", "model", "style", "turn", "finish")}
    return dict(metric=semantic.VERSION, review_sha256=collection.sha(folder / "final-hashes.json"),
                key_disputes=0, agreement=agreement, adjudicated=[], overall=stats(rows),
                breakdowns=groups, paired=paired(rows), records=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.directory, args.source), indent=2))
