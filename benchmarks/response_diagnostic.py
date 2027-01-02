"""Paired C12.7f diagnostic inputs and raw answer checks. No worker launches."""
import random

from benchmarks import compare, evaluation, study

CANDIDATES = ("qwen25-15b-q4@cuda", "smollm2-1.7b-q4@cuda")


def design(cases):
    train = {c["id"]: c for c in cases if c["split"] == "train"}
    probes = []

    def add(source, label, prompt, history, context="", **factors):
        c = train[source]
        probes.append(dict(id=label, source=source, task=c["task"], split="train",
                           prompt=prompt, history=history, context=context, factors=factors,
                           limit=c["limit"], difficulty=c["difficulty"], references=c["references"]))

    def paired(source, label, premise, question, **factors):
        for turn in ("direct", "history"):
            history = []
            if turn == "history":
                history = [dict(role="user", content=premise),
                           dict(role="assistant", content="Understood.")]
            prompt = question if history else premise+" "+question
            add(source, label+"-"+turn, prompt, history, turn=turn, **factors)

    for number in ("03", "08"):
        source = "c123-code-"+number+"-a"
        statement = train[source]["prompt"].split(" What does")[0].removeprefix("Python 3 statement: ")
        if not (statement.startswith("print(") and statement.endswith(")")):
            raise ValueError("Unexpected training statement")
        for form, snippet in (("print", statement), ("expression", statement[6:-1])):
            paired(source, "code-"+number+"-"+form, "Python 3: "+snippet,
                   "What integer does this print or evaluate to? Return only the digits.",
                   form=form)

    short, long = "c123-context-01-a", "c123-context-01-b"
    lines = train[short]["context"].splitlines()
    extended = train[long]["context"].splitlines()
    if (len(lines) != 3 or len(extended) != 62 or not set(lines) <= set(extended)
            or train[short]["references"] != train[long]["references"]):
        raise ValueError("Unexpected context pair")
    target, = [s for s in lines if s.startswith("PARCEL-17 |")]
    if sum(s.startswith("PARCEL-17 |") for s in extended) != 1:
        raise ValueError("Ambiguous tag")
    for source, n in ((short, 3), (long, 62)):
        for pos in (1, 3):
            records = [s for s in lines if s != target]
            records.insert(pos-1, target)
            if n == 62:
                records.extend(s for s in extended if s not in lines)
            for order in ("id-first", "tag-first"):
                def fields(line):
                    key, city, tag, status = line.split(" | ")
                    return line if order == "id-first" else " | ".join((tag, city, key, status))
                add(source, f"context-{n}-{pos}-{order}", train[source]["prompt"], [],
                    "\n".join(map(fields, records)), position=pos, order=order, size=n)

    for source in ("c123-math-05-a", "c123-reasoning-07-a"):
        premise, suffix = train[source]["prompt"].rsplit(" Return only ", 1)
        paired(source, train[source]["task"], premise, "Return only "+suffix)

    rng = random.Random(42)
    rng.shuffle(probes)
    slots = []
    for probe in probes:
        keys = list(CANDIDATES)
        rng.shuffle(keys)
        slots.extend(dict(probe=probe, candidate=k) for k in keys)
    return slots


def verify(config, slot, record):
    """Replay the frozen scorer on the verbatim answer, never execute model output."""
    if record["slot"] != slot:
        raise ValueError("Unexpected diagnostic target")
    case, key = slot["probe"], slot["candidate"]
    row = next(r for r in config["rows"] if r["id"] == key)
    trial, answer = record["trial"], record["answer"]
    if "error" in trial or case["split"] != "train" or key not in CANDIDATES:
        raise ValueError("Incomplete or invalid diagnostic")
    compare.validate_trial(config, row, study.analyze_case(case), trial, admitted=True)
    if (trial["cpu_affinity"] != [10] or trial["n_threads"] != 1 or trial["n_threads_batch"] != 1
            or trial["timing_condition"] != "single-efficiency-core-10"
            or trial["vram_samples"] < 2 or trial["vram_warning"] or trial["vram_read_errors"]
            or trial["output_limit"] != case["limit"] or not answer.strip()
            or trial["finish_reason"] not in ("stop", "length")
            or trial["truncated"] != (trial["finish_reason"] == "length")
            or (trial["history_tokens"] > 0) != bool(case["history"])):
        raise ValueError("Check restrictions, termination or telemetry")
    grades = evaluation.assess(case, answer, trial["truncated"])
    if any(trial[k] != v for k, v in grades.items()):
        raise ValueError("Raw answer and grades disagree")
    return grades
