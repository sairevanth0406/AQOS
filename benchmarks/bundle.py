"""Portable AQOS gradient trees. No pickle or executable model files."""
import hashlib
import json
import math
import re
import struct
import tempfile
from pathlib import Path

from aqos import core
from benchmarks import optimizer, study

VERSION = "aqos-trees-1"


def encode(model):
    if isinstance(model, float):
        return model

    def branch(tree, i=0):
        if tree.children_left[i] == -1:
            return float(tree.value[i, 0, 0])
        return [int(tree.feature[i]), float(tree.threshold[i]),
                branch(tree, tree.children_left[i]), branch(tree, tree.children_right[i])]

    return dict(base=float(model.init_.constant_.item()), rate=float(model.learning_rate),
                trees=[branch(estimator.tree_) for estimator in model.estimators_[:, 0]])


def estimate(bundle, x):
    # sklearn converts the feature matrix to float32 before testing thresholds.
    if len(x) != len(bundle["features"]) or not all(map(math.isfinite, x)):
        raise ValueError("Incompatible features")
    values = struct.unpack(f"{len(x)}f", struct.pack(f"{len(x)}f", *x))
    result = {}
    for name, model in bundle["models"].items():
        if isinstance(model, dict):
            y = model["base"]
            for node in model["trees"]:
                while isinstance(node, list):
                    feature, threshold, left, right = node
                    node = left if values[feature] <= threshold else right
                y += model["rate"] * node
        else:
            y = model
        if not math.isfinite(y):
            raise ValueError("Invalid estimate")
        result[name] = max(0., min(1., y) if name in ("quality","failure") else y)
    return result


def eligible(report, rows):
    policies = report["policies"]
    baselines = [policies[r["id"]] for r in rows] + [policies["heuristic"]]
    return [name for name in optimizer.PROFILES
            if (p := policies["adaptive_"+name])["failure_rate"] == 0
            and p["quality"] >= policies["heuristic"]["quality"]
            and all(p["score"] > b["score"] for b in baselines)]


def export(config, groups, models, report, root):
    from benchmarks import predictors

    rows = config["rows"]
    if config["schema"] != study.SCHEMA or not all("target" in r for r in rows):
        raise ValueError("Use a paired v2 study")
    cases = {case["id"]:case for case in config["cases"]}
    expected = {(k,i) for k in cases for i in range(config["repeats"])}
    if len(groups) != len(expected) or {(g["id"],g["repeat"]) for g in groups} != expected:
        raise ValueError("Incomplete groups")
    for g in groups:
        case = cases[g["id"]]
        if (g["schema"] != study.SCHEMA or g["split"] not in ("train","validation")
                or g["split"] != case["split"] or g["group_id"] != case["group_id"]
                or set(g["trials"]) != {r["id"] for r in rows}
                or any(t.get("skipped") or t.get("error") or t.get("vram_warning")
                       for t in g["trials"].values())):
            raise ValueError("Require complete paired measurements and original splits")
    payload = dict(version=VERSION, schema=study.SCHEMA, rows=rows,
                   profiles=config["profiles"], features=list(predictors.feature_names(rows[0])),
                   training_hash=core.signature([g for g in groups if g["split"]=="train"]),
                   case_hash=config["case_hash"], eligible=eligible(report,rows),
                   models={k:encode(m) for k,m in models.items()})
    matrix = [x for _,x,_ in predictors.observations(groups, rows)]
    portable = [estimate(payload,x) for x in matrix]
    for k, model in models.items():
        reference = [model]*len(matrix) if isinstance(model,float) else model.predict(matrix)
        for y, prediction in zip(reference, portable):
            value = max(0., min(1.,y) if k in ("quality","failure") else y)
            if not math.isfinite(y) or not math.isclose(value,prediction[k],abs_tol=1e-10):
                raise ValueError("Export changed predictions")
    raw = json.dumps(payload,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
    key = hashlib.sha256(raw).hexdigest()
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:
        f.write(raw)
    Path(f.name).replace(root/(key+".json"))
    return key


def load(root, key):
    from benchmarks import predictors

    if not re.fullmatch("[0-9a-f]{64}",key):
        raise ValueError("Invalid bundle ID")
    raw = (root/(key+".json")).read_bytes()
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("Bundle changed")
    data = json.loads(raw)
    if (data["version"] != VERSION or data["schema"] != study.SCHEMA
            or set(data["models"]) != set(predictors.TARGETS)
            or not data["rows"]
            or any(data["features"] != list(predictors.feature_names(r)) for r in data["rows"])):
        raise ValueError("Incompatible bundle")
    return data
