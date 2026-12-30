"""Offline experiment with fixed prompt splits and transparent CART classifier."""
import argparse
from collections import Counter
import json
import random
import re
from statistics import mean
import time
from pathlib import Path
from aqos import core as c

def quality(answer, reference, task):
    tokens = lambda text: re.findall(r"\w+",text.casefold())
    a, b = tokens(answer), tokens(reference)
    if task == "summary":
        return 2*sum((Counter(a)&Counter(b)).values())/(len(a)+len(b))
    return float(a == b)

def score(q, seconds, mb):
    return q - .2*min(seconds/30,1) - .1*min(mb/2048,1)

def fit(samples, indices=None, depth=4):
    """Split on minimum weighted Gini impurity."""
    if indices is None:
        indices = range(len(samples[0][0]))
    counts = Counter(y for x,y in samples)
    leaf = counts.most_common(1)[0][0]
    if len(counts)==1 or depth==0:
        return leaf
    def loss(group):
        return len(group)-sum(v*v for v in Counter(y for x,y in group).values())/len(group)
    best, split = loss(samples), None
    for i in indices:
        values = sorted(set(x[i] for x,y in samples))
        for lo,hi in zip(values,values[1:]):
            mid = (lo+hi)/2
            left = [s for s in samples if s[0][i]<=mid]
            right = [s for s in samples if s[0][i]>mid]
            value = loss(left)+loss(right)
            if value < best:
                best, split = value, (i,mid,left,right)
    if not split:
        return leaf
    i,mid,left,right = split
    return [i,mid,fit(left,indices,depth-1),fit(right,indices,depth-1)]

def predict(tree,x):
    while isinstance(tree,list):
        i,mid,left,right = tree
        tree = left if x[i]<=mid else right
    return tree

def choose(rows,x):
    path = c.LOCAL/"active.json"
    if path.exists():
        model = json.loads(path.read_text())
        if model["bank"] == c.signature(rows):
            return predict(model["tree"],x)

def collect(rows, cases, repeats, path, run=c.execute, probe=c.hardware):
    partition(cases)
    rng = random.Random(42)
    cap = min(r["ram_mb"] for r in rows)
    for case in cases:
        if case["split"] == "test":
            continue
        a = c.analyze(**{k:case[k] for k in ("prompt","context","limit","difficulty")})
        for ceiling in (None,cap):
            for repeat in range(repeats):
                hw = probe()
                options = c.rank(rows,a,hw,ceiling)
                group = dict(id=case["id"],group_id=case.get("group_id",case["id"]),
                             split=case["split"],task=a["task"],
                             repeat=repeat, cap=ceiling, hardware=hw, x=c.features(a,hw,ceiling),
                             heuristic=[r["id"] for r in options],trials={})
                rng.shuffle(options)
                for row in options:
                    try:
                        if not c.feasible(row,a,probe(),ceiling):
                            group["trials"][row["id"]] = dict(skipped=True,
                                error="Resource change",score=-1,quality=0)
                            continue
                        result = run(row,a)
                        q = quality(result.pop("answer"),case["reference"],a["task"])
                        trial = dict(result,quality=q,score=score(q,result["elapsed_s"],result["peak_mb"]))
                    except (ValueError,RuntimeError,OSError) as exc:
                        trial = dict(error=str(exc),score=-1,quality=0)
                    group["trials"][row["id"]] = trial
                c.log(path,group)

def partition(groups):
    seen = {}
    parts = {"train": [], "validation": [], "test": []}
    for g in groups:
        split = g["split"]
        if split not in parts:
            raise ValueError("Unknown dataset split")
        for key in [("id",g["id"]), ("family",g.get("group_id",g["id"]))]:
            if seen.setdefault(key,split) != split:
                raise ValueError("Related prompts cross dataset splits")
        parts[split].append(g)
    if not parts["train"] or not parts["validation"]:
        raise ValueError("Separate train and validation groups required")
    return parts["train"], parts["validation"]


def metrics(results):
    summary = {}
    for key in ("quality","score","elapsed_s","peak_mb","tokens_s","load_s","first_s"):
        values = [r[key] for r in results if r.get(key) is not None]
        summary[key] = mean(values) if values else None
    return dict(summary, failure_rate=mean("error" in r for r in results))


def fit_trees(training, rows, *, resource_only=False):
    if any(g["split"] != "train" for g in training):
        raise ValueError("Training groups only")
    train = []
    labels = {}
    for g in training:
        key = (g["id"],g["cap"])
        labels.setdefault(key,[]).append(g)
    for samples in labels.values():
        totals = {r["id"]:mean(g["trials"].get(r["id"],{"score":-1})["score"]
                                for g in samples) for r in rows}
        winner = max(totals,key=totals.get)
        if totals[winner]>-1:
            train.extend((g["x"],winner) for g in samples if winner in g["trials"])
    if not train:
        raise ValueError("Insufficient successful trials. Inspect trials.jsonl and bank readiness.")
    n = len(train[0][0])
    trees = {"learned":fit(train), "no_hardware":fit(train,range(n-2)),
             "no_difficulty":fit(train,[i for i in range(n) if i!=n-3])}
    if resource_only:
        trees['resource_only'] = fit(train, range(n-2,n))
    return trees


def evaluate(groups,rows):
    training, validation = partition(groups)
    if not any(any("error" not in t for t in g["trials"].values()) for g in validation):
        raise ValueError("Insufficient successful validation trials")
    trees = fit_trees(training, rows)
    report = {}
    for policy in [r["id"] for r in rows]+["heuristic",*trees]:
        results = []
        for g in validation:
            order = g["heuristic"]
            if policy in trees:
                choice = predict(trees[policy],g["x"])
                if choice not in order:
                    choice = next(iter(order),None)
            elif policy == "heuristic":
                choice = next(iter(order),None)
            else:
                choice = policy
            results.append(g["trials"].get(choice,dict(error="infeasible",score=-1,quality=0)))
        report[policy] = metrics(results)
    return trees["learned"],report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--output",type=Path,help="New directory for this experiment")
    parser.add_argument("--promote",action="store_true")
    args = parser.parse_args()
    rows = c.bank()
    if not all(r["ready"] for r in rows) or len(rows)<2 or args.repeats<2:
        parser.error("Provide at least two ready GGUF files and two repeats")
    cases = json.loads(Path("data/workload.json").read_text())
    folder = args.output or c.LOCAL/str(time.time_ns())
    if not folder.resolve().is_relative_to(c.LOCAL.resolve()):
        parser.error("Keep runs under local/")
    folder.mkdir(parents=True)
    path = folder/"trials.jsonl"
    (folder/"inputs.json").write_text(json.dumps(dict(rows=rows,cases=cases),indent=2))
    print(folder,flush=True)
    collect(rows,cases,args.repeats,path)
    groups = [json.loads(line) for line in path.read_text().splitlines()]
    tree, report = evaluate(groups,rows)
    candidate = dict(bank=c.signature(rows),tree=tree,run=folder.name)
    for name,data in [("candidate",candidate),("report",report)]:
        (folder/(name+".json")).write_text(json.dumps(data,indent=2))
    print(json.dumps(report,indent=2))
    best = max([report[r["id"]]["score"] for r in rows]+[report["heuristic"]["score"]])
    learned = report["learned"]
    if args.promote:
        if learned["score"]<=best or learned["failure_rate"] or learned["quality"]<report["heuristic"]["quality"]:
            raise SystemExit("Validation failed. Existing selector unchanged.")
        tmp = folder/"promote.tmp"
        tmp.write_text(json.dumps(candidate))
        tmp.replace(c.LOCAL/"active.json")

if __name__=="__main__":
    main()
