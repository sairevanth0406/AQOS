"""One CPU inference per process for deterministic unloading."""
import json
import sys
import time
from artifacts import checksum
from pathlib import Path

def main():
    from llama_cpp import Llama

    request = json.load(sys.stdin)
    config = request["config"]
    start = time.perf_counter()
    path = Path(config["file"])
    before = path.stat()
    actual = checksum(path)
    if actual != config["sha256"]:
        raise ValueError("Artifact verification failed")
    checked = time.perf_counter()
    model = Llama(model_path=config["file"], n_ctx=config["context"],
                  n_gpu_layers=0, verbose=False, seed=42)
    loaded = time.perf_counter()
    after = path.stat()
    if (before.st_size,before.st_mtime_ns,before.st_ino) != (after.st_size,after.st_mtime_ns,after.st_ino):
        raise ValueError("Artifact changed during loading")
    parts = []
    first = None
    count = 0
    for chunk in model.create_chat_completion(
        messages=[{"role":"user", "content":request["text"]}],
        temperature=0, max_tokens=request["limit"], stream=True
    ):
        delta = chunk["choices"][0]["delta"].get("content")
        if delta:
            first = first or time.perf_counter()
            parts.append(delta)
    answer = "".join(parts)
    count = len(model.tokenize(answer.encode(), add_bos=False))
    elapsed = time.perf_counter() - loaded
    metrics = {}
    if sys.platform == "win32":
        # A Windows venv launcher can be the PID observed by the parent.
        import psutil
        proc = psutil.Process()
        times = proc.cpu_times()
        metrics.update(worker_peak_bytes=proc.memory_info().peak_wset,
                       worker_cpu_s=times.user + times.system)
    print(json.dumps(dict(**metrics, answer=answer, tokens=count, load_s=loaded-checked,
                          verification_s=checked-start, executed_id=config["id"],
                          executed_digest=actual, executed_format=config["format"],
                          first_s=first-start if first else None,
                          generation_s=elapsed, tokens_s=count/max(elapsed, 1e-6))))

if __name__ == "__main__":
    main()
