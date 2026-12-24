"""One CPU inference per process for deterministic unloading."""
import json
import sys
import time

def main():
    from llama_cpp import Llama

    request = json.load(sys.stdin)
    config = request["config"]
    start = time.perf_counter()
    model = Llama(model_path=config["file"], n_ctx=config["context"],
                  n_gpu_layers=0, verbose=False, seed=42)
    loaded = time.perf_counter()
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
    print(json.dumps(dict(answer=answer, tokens=count, load_s=loaded-start,
                          first_s=first-start if first else None,
                          generation_s=elapsed, tokens_s=count/max(elapsed, 1e-6))))

if __name__ == "__main__":
    main()
