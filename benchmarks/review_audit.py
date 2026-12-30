"""Reproduce the C12.3c split screen without sending prompts to a model."""
import hashlib
import itertools
import json
import re
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

from benchmarks import evaluation
from benchmarks import study


def digest(path):
    # Use LF so Windows checkouts have the same identity as Git blobs.
    return hashlib.sha256(Path(path).read_text(encoding="utf8").encode()).hexdigest()


def instruction(row):
    prior = [m["content"] for m in row.get("history", []) if m["role"]=="user"]
    return " ".join(prior + [row["prompt"]])


def template(row):
    text = instruction(row).casefold().replace("return only the answer.", "")
    return re.sub(r"\d+", "#", text).strip()


def audit(rows, pilot):
    def key(r):
        return evaluation.normalized(instruction(r)), evaluation.normalized(r["context"])

    def screen(pairs):
        hits = Counter()
        for a,b in pairs:
            if a["task"] == b["task"] and SequenceMatcher(
                    None, template(a), template(b)).ratio() >= .85:
                hits[a["task"]] += 1
        return dict(sorted(hits.items()))

    groups = {}
    for row in rows:
        if groups.setdefault(row["group_id"],row["split"]) != row["split"]:
            raise ValueError("Split overlap: "+row["group_id"])
    cross = ((a,b) for a,b in itertools.combinations(rows,2) if a["split"]!=b["split"])
    return dict(groups=len(groups), cases=len(rows), splits=dict(Counter(r["split"] for r in rows)),
                repeated_inputs=len(rows)-len(set(map(key,rows))),
                shared_pilot_inputs=len(set(map(key,rows)) & set(map(key,pilot))),
                cross_split_template_pairs=screen(cross),
                pilot_template_pairs=screen(itertools.product(rows,pilot)),
                largest_required=max(study.analyze_case(r)["required"] for r in rows))


if __name__=="__main__":
    path = Path("data/candidate_cases.json")
    development = audit(evaluation.cases(path), evaluation.cases())
    report = audit(json.loads(path.read_text(encoding="utf8")), evaluation.cases())
    print(json.dumps(dict(sha256_lf=digest(path), development=development, **report), indent=2))
