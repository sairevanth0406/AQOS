"""Single-use worker with an optional second benchmark request."""
import json
import hashlib
import sys
import os
import time
from aqos.artifacts import checksum
from pathlib import Path
from aqos.workload_features import measure

def runtime_info(model, context):
    template = model.metadata.get("tokenizer.chat_template")
    if not template or not template.strip() or not model.chat_format:
        raise ValueError("Missing embedded chat template")
    trained = model._model.n_ctx_train()
    if model.n_ctx() < context or trained < context:
        raise ValueError("Context exceeds runtime or training capacity")
    return dict(chat_format=model.chat_format, trained_context=trained,
                architecture=model.metadata["general.architecture"],
                template_sha256=hashlib.sha256(template.encode()).hexdigest())


def main():
    from llama_cpp import Llama, llama_supports_gpu_offload, __version__

    request = json.load(sys.stdin)
    config = request["config"]
    start = time.perf_counter()
    path = Path(config["file"])
    before = path.stat()
    actual = checksum(path)
    if actual != config["sha256"]:
        raise ValueError("Artifact verification failed")
    checked = time.perf_counter()
    gpu = request.get("gpu", False)
    if gpu and not llama_supports_gpu_offload():
        raise RuntimeError("GPU runtime unavailable")
    model = Llama(model_path=config["file"], n_ctx=config["context"],
                  n_gpu_layers=-1 if gpu else 0, verbose=gpu, seed=42)
    info = runtime_info(model, config['context'])
    loaded = time.perf_counter()
    after = path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino) != (after.st_size,after.st_mtime_ns,after.st_ino):
        raise ValueError("Artifact changed during loading")
    def infer(payload, begin, verified, ready):
        return generate(model, payload, config, gpu, __version__, actual,
                        info.copy(), begin, verified, ready)

    result = infer(request, start, checked, loaded)
    if "followup" in request:
        result["cold_done"] = time.perf_counter()
        now = time.perf_counter()
        result["warm"] = infer(request["followup"], now, now, now)
        result["warm_elapsed_s"] = time.perf_counter() - now
        result["warm_done"] = time.perf_counter()
    print(json.dumps(result))


def generate(model, request, config, gpu, version, actual, info, start, checked, loaded):
    finish_reason = None
    parts = []
    first = None
    count = 0
    messages = request.get("history", []) + [{"role":"user", "content":request["text"]}]
    for chunk in model.create_chat_completion(
        messages=messages,
        temperature=0, max_tokens=request["limit"], stream=True
    ):
        choice = chunk["choices"][0]
        finish_reason = choice.get("finish_reason") or finish_reason
        delta = choice["delta"].get("content")
        if delta:
            first = first or time.perf_counter()
            parts.append(delta)
    answer = "".join(parts)
    elapsed = time.perf_counter() - loaded
    measured = time.perf_counter()
    count = len(model.tokenize(answer.encode(), add_bos=False))
    info.update(measure(model, messages))
    info["measurement_s"] = time.perf_counter() - measured
    metrics = dict(info, device="cuda" if gpu else "cpu", runtime_version=version,
                   worker_pid=os.getpid(), finish_reason=finish_reason,
                   truncated=None if finish_reason not in ("length","stop") else finish_reason=="length",
                   output_limit=request["limit"])
    if sys.platform == "win32":
        # A Windows venv launcher can be the PID observed by the parent.
        import psutil
        proc = psutil.Process()
        times = proc.cpu_times()
        metrics.update(worker_peak_bytes=proc.memory_info().peak_wset,
                       worker_cpu_s=times.user + times.system)
    return dict(**metrics, answer=answer, tokens=count, load_s=loaded-checked,
                          verification_s=checked-start, executed_id=config["id"],
                          executed_model_id=config["model_id"],
                          executed_digest=actual, executed_format=config["format"],
                          first_s=first-start if first else None,
                          generation_s=elapsed, tokens_s=count/max(elapsed, 1e-6))

if __name__ == "__main__":
    main()
