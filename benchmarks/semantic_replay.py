"""Validate the diagnostic final-value metric locally without launching workers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

from benchmarks import checkpoint, response_report, semantic
from benchmarks.expanded_audit import read


def ratio(n, d):
    return n / d if d else None


def summary(rows):
    table = {actual: dict.fromkeys(("correct", "wrong", "abstain"), 0)
             for actual in ("correct", "wrong", "unresolved")}
    for r in rows:
        table[r["review"]][r["verdict"]] += 1
    tp = table["correct"]["correct"]
    positives = sum(v["correct"] for v in table.values())
    abstained = sum(v["abstain"] for v in table.values())
    return dict(n=len(rows), review_by_prediction=table,
                strict=sum(r["strict"] for r in rows),
                credited=sum(r["credited"] for r in rows),
                bare_format=sum(r["bare_format"] is True for r in rows),
                accepted=positives, rejected=sum(v["wrong"] for v in table.values()),
                abstained=abstained, coverage=ratio(len(rows)-abstained, len(rows)),
                precision=ratio(tp, positives), recall=ratio(tp, sum(table["correct"].values())),
                additional=sum(r["verdict"] == "correct" and not r["credited"] for r in rows),
                lost=sum(r["verdict"] != "correct" and r["credited"] for r in rows))


def controls(cases, excluded_groups):
    """Synthetic parser checks on training families outside the response study."""
    checks = Counter()
    groups = set()
    prompts = 0
    for c in cases:
        task = c["task"]
        if (c["split"] != "train" or c["group_id"] in excluded_groups
                or task not in {"context", "math", "code"} or len(c["references"]) != 1):
            continue
        key = c["references"][0]
        if not re.fullmatch(r"-?[0-9]+", key):
            continue
        prompts += 1
        groups.add(c["group_id"])
        wrong = str(int(key) + 1)
        if task == "context":
            wrong = f"{(int(key)+1) % 100000:05d}"
        label = {"math": "Answer: ", "context": "Tag: ", "code": "Output: "}[task]
        trials = [
            ("bare", key, "stop", "correct"),
            ("wrapped", label + key, "stop", "correct"),
            ("wrong", label + wrong, "stop", "wrong"),
            ("negated", "Not " + key, "stop", "abstain"),
            ("alternative", f"{wrong} or {key}", "stop", "abstain"),
            ("conflict", f"{label}{key}. {label}{wrong}.", "stop", "abstain"),
            ("intermediate", f"I saw {key}. {label}{wrong}.", "stop", "abstain"),
            ("truncated", label + key, "length", "abstain"),
        ]
        for name, text, finish, expected in trials:
            if semantic.assess(c, text, finish)["verdict"] != expected:
                raise ValueError(f"Unexpected control outcome for {c['id']} / {name}")
            checks[name] += 1
    if not checks:
        raise ValueError("No independent training families for parser checks")
    return dict(prompts=prompts, groups=len(groups), passed=sum(checks.values()), by_type=dict(checks))


def stress(case, text, prediction):
    """Only in-memory variants. Appending a candidate value must never grant credit."""
    key = case["references"][0]
    checks = [
        ("negated", "Not " + text, "stop"),
        ("alternative", text + " or " + key, "stop"),
        ("incomplete", text, "length"),
    ]
    passed = Counter()
    for name, variant, finish in checks:
        if semantic.assess(case, variant, finish)["verdict"] != "abstain":
            raise ValueError(f"Unexpected decision for {name} on {case['id']}")
        passed[name] += 1
    if prediction["verdict"] == "correct":
        # Preserve type and width while changing the last digit of the reference.
        other = key[:-1] + str((int(key[-1]) + 1) % 10)
        changed = semantic.assess(dict(case, references=[other]), text, "stop")
        if changed["verdict"] != "wrong" or changed["value"] != prediction["value"]:
            raise ValueError(f"Key-dependent extraction on {case['id']}")
        passed["changed_key"] += 1
    return passed


def replay(directory, source):
    hashes = read(directory / "evidence-hashes.json")
    for name in ("review.json", "digests.json", "plan.json"):
        if checkpoint.digest(directory / name) != hashes[name]:
            raise ValueError(f"Changed evidence: {name}")
    reviews = response_report.load_records(directory, source)
    digests = read(directory / "digests.json")
    cases = read(source / "source" / source.name / "inputs.json")["cases"]
    training = {c["id"]: c["group_id"] for c in cases if c["split"] == "train"}
    excluded = {training[r["source"]] for r in reviews}
    perturbations = Counter()
    rows = []
    for ref in reviews:
        name = ref["file"]
        data = (directory / "responses" / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != digests[name]:
            raise ValueError(f"Response changed: {name}")
        item = json.loads(data)
        # The parser never receives review labels, model identity or frozen grades.
        result = semantic.assess(item["slot"]["probe"], item["answer"], item["trial"]["finish_reason"])
        perturbations.update(stress(item["slot"]["probe"], item["answer"], result))
        rows.append(dict(file=name, task=ref["task"], model=ref["model"], probe=ref["probe"],
                         review=ref["verdict"], strict=ref["strict"], credited=ref["credited"],
                         finish=item["trial"]["finish_reason"], **result))
    breakdowns = {key: {v: summary([r for r in rows if r[key] == v])
                        for v in sorted({r[key] for r in rows})}
                  for key in ("task", "model", "finish")}
    return dict(metric=semantic.VERSION, diagnostic_only=True, overall=summary(rows),
                breakdowns=breakdowns, controls=controls(cases, excluded),
                perturbations=dict(perturbations),
                evidence_sha256=checkpoint.digest(directory / "evidence-hashes.json"),
                records=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    report = replay(args.directory, args.source)
    checkpoint.save(args.directory / f"{semantic.VERSION}.json", report)
    print(json.dumps({k: report[k] for k in ("metric", "overall", "controls", "perturbations")}, indent=2))


if __name__ == "__main__":
    main()
