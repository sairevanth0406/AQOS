"""Measure formatted input sizes offline. No generation, prompt logging or policy changes."""
from contextlib import closing
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

from aqos import core, workload_features
from aqos.artifacts import checksum
from benchmarks import evaluation, study


class Captured(Exception):
    pass


def measure(model, case):
    analysis = study.analyze_case(case)
    messages = analysis["history"] + [{"role": "user", "content": analysis["text"]}]
    content = workload_features.measure(model, messages)["content_tokens"]

    def capture(tokens, **kwargs):
        raise Captured(len(tokens))

    # Intercept the exact token list after the runtime adds its template and BOS.
    with patch.object(model, "generate", capture):
        try:
            list(model.create_chat_completion(messages=messages, temperature=0,
                                             max_tokens=case["limit"], stream=True))
        except Captured as exc:
            formatted = exc.args[0]
        else:
            raise RuntimeError("No token capture")
    return dict(id=case["id"], history=len(analysis["history"]), content=content,
                formatted=formatted, overhead=formatted-content,
                estimate_error=analysis["approx_tokens"]-formatted,
                margin=analysis["required"]-case["limit"]-formatted,
                total=formatted+case["limit"])


def summary(rows):
    return dict(cases=len(rows), overhead=sorted(set(r["overhead"] for r in rows)),
                mae=round(statistics.mean(abs(r["estimate_error"]) for r in rows), 2),
                under=sum(r["estimate_error"] < 0 for r in rows),
                min_margin=min(r["margin"] for r in rows),
                max_total=max(r["total"] for r in rows))


def main():
    from llama_cpp import Llama, __version__
    cases = evaluation.cases(Path("data/candidate_cases.json"))
    lock = json.loads(Path("data/development_lock.json").read_text(encoding="utf8"))
    freeze = study.verify_development(cases, lock, Path(evaluation.__file__).read_text(encoding="utf8"))
    bank = {r["id"]: r for r in core.bank(preflight=True)}
    folder = core.LOCAL / "tokenizers" / str(time.time_ns())
    print(folder, flush=True)
    failed = False
    for key in study.EXPANDED:
        r = bank[key]
        if not core.feasible(r, study.analyze_case(cases[0]), core.hardware()):
            raise RuntimeError("Unavailable or low memory: " + key)
        if checksum(r["file"]) != r["sha256"]:
            raise RuntimeError("Changed model: " + key)
        with closing(Llama(model_path=r["file"], n_ctx=r["context"], n_gpu_layers=0,
                   verbose=False, seed=42)) as model:
            rows = [measure(model, case) for case in cases]
            stats = summary(rows)
            core.log(folder/"counts.jsonl", dict(**freeze, variant=key, digest=r["sha256"],
                     runtime=__version__, chat_format=model.chat_format, stats=stats, counts=rows))
            print(key, stats, flush=True)
            failed |= stats["min_margin"] < 0 or stats["max_total"] > r["context"]
    if failed:
        raise SystemExit("Admission bound exceeded")


if __name__ == "__main__":
    main()
