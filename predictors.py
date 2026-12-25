"""Option A: fit AQOS regressors from local benchmark attempts only.

The pretrained language model is external to this module. No model weights
are imported, and this pilot comparison cannot activate a serving policy.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean

import core
import experiment

TARGETS = ("quality", "elapsed_s", "peak_mb", "failure")
FEATURES = (*core.TASKS, "approx_tokens", "context_bytes", "limit",
            "difficulty", "available_mb", "cpu_pct", "total_mb", "bits", "ram_mb")


def vector(group, row):
    x = [*group["x"], group["hardware"]["total_mb"], row["bits"], row["ram_mb"]]
    if len(x) != len(FEATURES) or not all(math.isfinite(v) for v in x):
        raise ValueError("Invalid feature vector")
    return x


def observations(groups, rows):
    registry = {r["id"]: r for r in rows}
    for group in groups:
        for key, trial in group["trials"].items():
            if trial.get("skipped") or trial.get("error") == "Resource change":
                continue
            values = {"failure": int("error" in trial)}
            if not values["failure"]:
                values.update({name: trial[name] for name in TARGETS[:-1]})
                if (not all(math.isfinite(v) for v in values.values())
                        or not 0 <= values["quality"] <= 1
                        or min(values["peak_mb"], values["elapsed_s"]) <= 0):
                    raise ValueError("Invalid benchmark measurement")
            yield key, vector(group, registry[key]), values


def fit(training, rows):
    from sklearn.ensemble import GradientBoostingRegressor

    if any(g["split"] != "train" for g in training):
        raise ValueError("Only training groups may enter fit")
    data = list(observations(training, rows))
    coverage = Counter(k for k, _, y in data if not y["failure"])
    if len(rows) < 2 or any(not coverage[r["id"]] for r in rows):
        raise ValueError("Need successful training observations for every variant")
    models = {}
    for name in TARGETS:
        xy = [(x, y[name]) for _, x, y in data if name in y]
        x, y = zip(*xy)
        if len(set(y)) == 1:
            # A single observed outcome cannot establish generalization.
            models[name] = float(y[0])
        else:
            estimator = GradientBoostingRegressor(
                n_estimators=40, learning_rate=.08, max_depth=2,
                min_samples_leaf=2, random_state=42)
            models[name] = estimator.fit(x, y)
    return models


def predict(models, x):
    result = {}
    for name, model in models.items():
        value = model if isinstance(model, float) else float(model.predict([x])[0])
        if not math.isfinite(value):
            raise ValueError("Invalid prediction")
        result[name] = max(0., min(value, 1.) if name in ("quality","failure") else value)
    return result


def utility(pred, hw, cap):
    available = core.budget(hw, cap)
    if available <= 0:
        raise ValueError("No usable memory")
    pressure = 1 - min(1., max(0., hw["free_mb"] / hw["total_mb"]))
    # Cold execution already includes the load. No second switching charge.
    return (pred["quality"] - .20 * min(1., pred["elapsed_s"] / 30)
            - .10 * (1 + pressure) * min(1., pred["peak_mb"] / available)
            - pred["failure"])


def rank(models, group, rows):
    # Replay exactly the candidates that passed the original hard filters.
    options = []
    for row in rows:
        if row["id"] not in group["heuristic"]:
            continue
        pred = predict(models, vector(group, row))
        options.append(dict(id=row["id"], estimates=pred, ram_mb=row["ram_mb"],
                            utility=utility(pred, group["hardware"], group["cap"])))
    return sorted(options, key=lambda r: (-r["utility"], r["ram_mb"], r["id"]))


def evaluate(groups, rows):
    training, validation = experiment.partition(groups)
    models = fit(training, rows)
    errors = {k: [] for k in TARGETS}
    for _, x, y in observations(validation, rows):
        pred = predict(models, x)
        for key, value in y.items():
            errors[key].append(abs(pred[key] - value))
    if not errors["quality"]:
        raise ValueError("No successful validation attempts")
    _, report = experiment.evaluate(groups, rows)
    choices, results = [], []
    for group in validation:
        order = rank(models, group, rows)
        key = order[0]["id"] if order else None
        choices.append(dict(case=group["id"], repeat=group["repeat"], cap=group["cap"],
                            selected=key, candidates=order))
        results.append(group["trials"].get(key, dict(score=-1, quality=0, error="infeasible")))
    report["optimizer"] = experiment.metrics(results)
    return dict(mode="offline cold replay", bank=core.signature(rows),
                feature_names=FEATURES, training_groups=len(training),
                validation_groups=len(validation), policies=report,
                constant_targets=[k for k,v in models.items() if isinstance(v,float)],
                validation_mae={k:mean(v) for k,v in errors.items()},
                choices=choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path,help="Directory produced by experiment.py")
    args = parser.parse_args()
    rows = json.loads((args.run/"inputs.json").read_text(encoding="utf8"))["rows"]
    groups = [json.loads(line) for line in (args.run/"trials.jsonl").read_text(
        encoding="utf8").splitlines()]
    report = evaluate(groups, rows)
    out = args.run/"predictor_report.json"
    out.write_text(json.dumps(report, indent=2, allow_nan=False),encoding="utf8")
    print(out)
    print(json.dumps(report["policies"], indent=2))


if __name__ == "__main__":
    main()
