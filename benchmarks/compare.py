"""C15 paired validation replay. Never opens private cases or activates a policy."""
from collections import Counter, defaultdict
import math
import random
from statistics import fmean

from aqos import core
from benchmarks import experiment, optimizer, predictors, study

PRIMARY = "adaptive_balanced"
MASKS = {
    PRIMARY: set(),
    "without_load_features": {"available_mb", "cpu_pct", "total_mb", "gpu_known",
                              "gpu_total_mb", "gpu_free_mb", "gpu_pct"},
    "without_user_difficulty": {"difficulty"},
}
METRICS = ("score", "quality", "strict_quality", "miss", "elapsed_s", "peak_mb")


def validate(config, groups):
    rows = config["rows"]
    keys = {r["id"] for r in rows}
    if (config["schema"] != study.SCHEMA or len(keys) != len(rows) or len(keys) < 2
            or any(r["target"] not in ("cpu","cuda")
                   or r["id"] != r["artifact_id"]+"@"+r["target"] for r in rows)):
        raise ValueError("Expected unique v2 model/device candidates")
    cases = {c["id"]:c for c in config["cases"]}
    if len(cases) != len(config["cases"]) or any(c["split"] not in ("train","validation")
                                               for c in cases.values()):
        raise ValueError("Use unique public development cases only")
    if type(config["repeats"]) is not int or config["repeats"] < 1:
        raise ValueError("Invalid repeat count")
    expected = {(k,i) for k in cases for i in range(config["repeats"])}
    if len(groups) != len(expected) or {(g["id"],g["repeat"]) for g in groups} != expected:
        raise ValueError("Missing or duplicated case/repeat")
    validate_records(config, groups)
    return experiment.partition(groups)


def validate_records(config, groups):
    """Validate measurements independently of the full-run coverage gate."""
    cases = {c["id"]: c for c in config["cases"]}
    rows = config["rows"]
    keys = {r["id"] for r in rows}
    for g in groups:
        case = cases[g["id"]]
        a = study.analyze_case(case)
        order = study.admitted(rows,a,g["hardware"],config["profiles"])
        if (any(g[k] != case[k] for k in ("split","group_id","task"))
                or g["schema"] != study.SCHEMA or g["cap"] is not None
                or g["x"] != core.features(a,g["hardware"]) or g["signals"] != a["signals"]
                or g["heuristic"] != [r["id"] for r in order] or set(g["trials"]) != keys):
            raise ValueError("Case, split, features, admission or inventory mismatch")
        for row in rows:
            validate_trial(config, row, a, g["trials"][row["id"]], row["id"] in g["heuristic"])


def validate_trial(config, row, a, t, admitted):
    """Shared execution checks for paired groups and individual measurements."""
    if t["requested_device"] != row["target"]:
        raise ValueError("Requested device mismatch")
    if "error" in t:
        if t["score"] != -1 or t["quality"] != 0:
            raise ValueError("Invalid failure penalty")
        return
    version = (config["profiles"][row["artifact_id"]]["runtime"]
               if row["target"] == "cuda" else row["identity"]["runtime"])
    if (t.get("skipped") or not admitted
            or study.reason(row,a,t["launch"],config["profiles"])
            or t["device"] != row["target"] or t["runtime_version"] != version
            or t["executed_id"] != row["artifact_id"] or t["executed_digest"] != row["sha256"]
            or t["executed_format"] != row["format"] or t["executed_model_id"] != row["model_id"]
            or not 0 <= t["strict_quality"] <= t["quality"] <= 1
            or not all(core.valid_peak(t[k]) for k in ("elapsed_s","first_s","peak_mb","tokens_s"))
            or not math.isclose(t["score"],experiment.score(t["quality"],t["elapsed_s"],t["peak_mb"]))):
        raise ValueError("Invalid execution identity, capacity or metrics")


def train(training, rows):
    names = predictors.feature_names(rows[0])
    models = {}
    for name, fields in MASKS.items():
        exclude = {names.index(field) for field in fields}
        models[name] = (predictors.fit(training,rows,exclude=exclude),exclude)
    return models, experiment.fit_trees(training,rows,resource_only=True)


def select(g, rows, fitted, resident=None):
    """Accept pre-decision fields only. No validation trial is used in ranking."""
    models, trees = fitted
    order = g["heuristic"]
    fallback = next(iter(order),None)
    choices = {"heuristic":fallback}
    for r in rows:
        choices["fixed/"+r["id"]] = r["id"] if r["id"] in order else None
    for name,tree in trees.items():
        key = experiment.predict(tree,g["x"])
        # A deterministic neutral tie-break for restricted-feature trees.
        label = "prompt_only" if name == "no_hardware" else name
        choices["tree/"+label] = key if key in order else (
            fallback if name=="learned" else min(order,default=None))
    for name,(model,exclude) in models.items():
        estimates = {r["id"]:predictors.predict(model,predictors.mask(predictors.vector(g,r),exclude))
                     for r in rows if r["id"] in order}
        decision = optimizer.decide(g,rows,estimates)
        choices[name] = decision["selected"]
        if name != PRIMARY:
            continue
        for profile in ("latency","quality"):
            choices["adaptive_"+profile] = optimizer.decide(g,rows,estimates,profile)["selected"]
        for term in ("memory","risk","latency"):
            best = max(decision["ranking"],key=lambda r:(
                r["utility"]-r["terms"][term], -order.index(r["id"])),default=None)
            choices["without_"+term+"_cost"] = best["id"] if best else decision["selected"]
        if resident and resident["current"] in order:
            choices["resident_scenario"] = optimizer.decide(g,rows,estimates,resident=resident)["selected"]
    return choices


def outcome(group, key):
    if key is None:
        status = "infeasible"
    else:
        trial = group["trials"][key]
        status = "skipped" if trial.get("skipped") else "failed" if "error" in trial else "success"
        if status == "success":
            return dict(trial, status=status, miss=0)
    return dict(status=status, score=-1., quality=0., strict_quality=0., miss=1)


def percentile(values, p):
    data = sorted(values)
    if not data:
        return None
    index = (len(data)-1)*p
    lo,hi = math.floor(index),math.ceil(index)
    return data[lo]+(index-lo)*(data[hi]-data[lo])


def paired(records, draws, seed):
    """Equal-weight group means keep repeats and related prompts in one cluster."""
    by_group = defaultdict(list)
    for family, left, right in records:
        by_group[family].append(left-right)
    values = [fmean(by_group[k]) for k in sorted(by_group)]
    result = dict(pairs=len(records), groups=len(values), delta=fmean(values) if values else None,
                  ci95=None, positive=sum(x>0 for x in values), negative=sum(x<0 for x in values))
    if len(values) >= 2:
        rng = random.Random(seed)
        samples = [fmean(rng.choices(values,k=len(values))) for _ in range(draws)]
        result["ci95"] = [percentile(samples,p) for p in (.025,.975)]
    return result


def summarize(results):
    successful = [r for r in results if not r["miss"]]
    summary = dict(n=len(results), counts=dict(Counter(r["status"] for r in results)),
                   miss_rate=fmean(r["miss"] for r in results),
                   truncated=sum(r.get("truncated") is True for r in successful),
                   wrapped=sum(r.get("scoring_method")=="wrapped" for r in successful))
    for metric in ("score","quality","strict_quality"):
        summary[metric] = fmean(r[metric] for r in results)
    for metric in ("elapsed_s","first_s","tokens_s","peak_mb","gpu_peak_used_mb","worker_vram_peak_mb"):
        xs = [r[metric] for r in successful if r.get(metric) is not None]
        summary[metric] = dict(n=len(xs),mean=fmean(xs) if xs else None,
                               p50=percentile(xs,.5),p95=percentile(xs,.95))
    return summary


def evaluate(config, groups, draws=2000, seed=42, resident=None):
    training, validation = validate(config,groups)
    rows = config["rows"]
    fitted = train(training,rows)
    selections, outcomes = [], defaultdict(list)
    switches = []
    for g in validation:
        inputs = {k:g[k] for k in ("hardware","signals","cap","heuristic","x")}
        choice = select(inputs,rows,fitted,resident)
        if "resident_scenario" in choice:
            switches.append(choice.pop("resident_scenario") != choice[PRIMARY])
        selections.append(dict(case=g["id"], repeat=g["repeat"], selected=choice))
        for name,key in choice.items():
            outcomes[name].append(outcome(g,key))
    policies = {}
    for name,results in outcomes.items():
        stats = summarize(results)
        stats["tasks"] = {task:summarize([r for g,r in zip(validation,results) if g["task"]==task])
                          for task in sorted({g["task"] for g in validation})}
        stats["paired"] = {}
        for metric in METRICS:
            pairs = [(g["group_id"],a[metric],b[metric])
                     for g,a,b in zip(validation,outcomes[PRIMARY],results) if metric in a and metric in b]
            stats["paired"][metric] = paired(pairs,draws,seed)
        stats["different_choices"] = sum(s["selected"][name]!=s["selected"][PRIMARY] for s in selections)
        policies[name] = stats
    baselines = [n for n in policies if n.startswith(("fixed/","tree/")) or n=="heuristic"]
    best = max(baselines,key=lambda n:policies[n]["score"])
    audit = Counter("skipped" if t.get("skipped") else "failed" if "error" in t else "success"
                    for g in groups for t in g["trials"].values())
    warnings = sum(bool(t.get("vram_warning")) for g in groups for t in g["trials"].values())
    constants = [k for k,m in fitted[0][PRIMARY][0].items() if isinstance(m,float)]
    return dict(constant_targets=constants, version="aqos-comparison-1", scope="validation first choice only", primary=PRIMARY,
                study=core.signature(config), observations=core.signature(groups),
                validation_slots=len(validation), training_slots=len(training), audit=dict(audit),
                vram_warnings=warnings, bootstrap=dict(draws=draws,seed=seed,unit="group_id"),
                best_observed_baseline=best, policies=policies, choices=selections,
                switching_sensitivity=None if not resident else dict(assumptions=resident,
                    eligible=len(switches),changed=sum(switches)))
