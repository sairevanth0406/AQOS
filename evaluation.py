"""Evaluation for the small, single-answer pilot. Never run generated programs."""
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata

METRICS = dict(knowledge="exact", math="numeric", code="output", reasoning="exact",
               summary="rouge_l_f1", translation="chrf2", context="exact")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def normalized(s):
    return " ".join(unicodedata.normalize("NFC", s).casefold().split()).rstrip(".!?")


def rouge_l(a,b):
    a,b = re.findall(r"\w+",a),re.findall(r"\w+",b)
    last = [0]*(len(b)+1)
    for token in a:
        row = [0]
        for j, other in enumerate(b,1):
            row.append(last[j-1]+1 if token==other else max(last[j],row[-1]))
        last = row
    return 2*last[-1]/max(1,len(a)+len(b))


def chrf(a,b):
    # Sentence-level character n-grams, effective orders 1..6, beta 2.
    a,b = a.replace(" ",""), b.replace(" ","")
    orders = min(len(a),len(b),6)
    if not orders:
        return 0.
    p = r = 0.
    for n in range(1,orders+1):
        def grams(s):
            return Counter(s[i:i+n] for i in range(len(s)-n+1))
        overlap = sum((grams(a)&grams(b)).values())
        p += overlap/(len(a)-n+1)
        r += overlap/(len(b)-n+1)
    return 5*p*r/(orders*(4*p+r)) if p else 0.


def score(case,answer):
    metric = METRICS[case["task"]]
    def single(ref):
        if metric=="numeric":
            s = answer.strip().replace("−","-")
            return float(bool(NUMBER.fullmatch(s)) and Decimal(s)==Decimal(ref))
        if metric=="output":
            return float(answer.strip()==ref.strip())
        a,b = normalized(answer),normalized(ref)
        if metric=="rouge_l_f1":
            return rouge_l(a,b)
        if metric=="chrf2":
            return chrf(a,b)
        return float(a==b)
    return max(single(ref) for ref in case["references"])


def cases(path=Path("pilot_cases.json")):
    data = json.loads(Path(path).read_text(encoding="utf8"))
    seen, groups, prompts = set(), {}, set()
    for c in data:
        key, group, split = c["id"],c["group_id"],c["split"]
        fingerprint = (normalized(c["prompt"]),normalized(c["context"]))
        refs = c["references"]
        if (not key or not group or key in seen or fingerprint in prompts
                or split not in ("train","validation","test")
                or groups.setdefault(group,split)!=split or not c["prompt"].strip()
                or not isinstance(refs,list) or not refs or not all(isinstance(r,str) and r.strip() for r in refs)
                or c["task"] not in METRICS or not 1<=c["limit"]<=1024
                or c["difficulty"] not in range(4)):
            raise ValueError(f"Invalid, duplicate or overlapping case: {key}")
        if c["task"]=="math" and not all(NUMBER.fullmatch(r) for r in refs):
            raise ValueError("Expected numerical reference")
        seen.add(key)
        prompts.add(fingerprint)
    for split in ("train","validation"):
        if {c["task"] for c in data if c["split"]==split} != set(METRICS):
            raise ValueError("Incomplete pilot task coverage")
    return [c for c in data if c["split"]!="test"]
