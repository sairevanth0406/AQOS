"""Opt-in first choice for local chat. Baseline owns retries and rollback."""
import os

from aqos import core, devices
from benchmarks import bundle, optimizer, predictors, study


def plan(candidates, analysis, hardware):
    key = os.getenv("AQOS_POLICY_ID", "")
    profile = os.getenv("AQOS_POLICY_PROFILE", "balanced")
    if not key or not candidates:
        return None
    try:
        saved = bundle.load(core.LOCAL/"predictors", key)
        if profile not in optimizer.PROFILES or profile not in saved["eligible"]:
            return dict(status="profile not qualified")
        current = {r["id"]:r for r in candidates}
        profiles = devices.profiles()
        options = {}
        for item in saved["rows"]:
            variant = item["artifact_id"]
            if variant not in current:
                continue
            row = current[variant]
            if (item["identity"] != row.get("identity") or item["ram_mb"] != row["ram_mb"]
                    or item["sha256"] != row["sha256"]):
                return dict(status="inventory changed")
            if item["target"] == "cuda":
                if profiles.get(variant) != saved["profiles"].get(variant):
                    return dict(status="CUDA profile changed")
                if not devices.candidate(row,hardware,profiles):
                    continue
            options[item["id"]] = item
        if {r["artifact_id"] for r in options.values()} != set(current):
            return dict(status="incomplete coverage")
        order = sorted(options,key=lambda k:(list(current).index(options[k]["artifact_id"]),
                                           options[k]["target"] != "cuda"))
        group = dict(hardware=hardware, cap=None, heuristic=order,
                     x=core.features(analysis,hardware), signals=analysis["signals"])
        estimates = {k:bundle.estimate(saved,predictors.vector(group,r)) for k,r in options.items()}
        decision = optimizer.decide(group,list(options.values()),estimates,profile)
        if not decision["ranking"]:
            return dict(status="no usable prediction")
        selected = options[decision["selected"]]
        return dict(status="applied", bundle_id=key, profile=profile,
                    variant=selected["artifact_id"], target=selected["target"],
                    terms=decision["ranking"][0]["terms"])
    except (OSError, ValueError, TypeError, LookupError, ArithmeticError, AttributeError, RecursionError):
        return dict(status="unavailable or incompatible bundle")
