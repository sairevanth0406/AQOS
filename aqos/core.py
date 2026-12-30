"""Local, cold-start CPU routing. All sizes in MiB."""
import hashlib
import math
import json
import re
import shutil
import subprocess
import sys
import time
import uuid
from importlib import metadata
from pathlib import Path

import psutil
from aqos import registry
from aqos.workload_features import describe

LOCAL = Path("local")
TASKS = ["general", "translation", "summary", "code", "math", "context"]
RULES = [r"translate|translation", r"summar|abstract", r"python|function|code|sql",
         r"solve|calculate|equation|\d\s*[-+*/]", r"passage|document|context"]

def parse_devices(output):
    devices = []
    for index, line in enumerate(output.strip().splitlines()):
        try:
            name, total, free, usage = line.rsplit(",", 3)
            total, free, usage = int(total), int(free), int(usage)
        except ValueError:
            continue
        if total > 0 and 0 <= free <= total and 0 <= usage <= 100:
            devices.append(dict(index=index, name=name.strip(), total_mb=total,
                                free_mb=free, utilization_pct=usage))
    return devices or None


def hardware():
    data = dict(cpu_count=psutil.cpu_count(), cpu_pct=psutil.cpu_percent(.05), gpu=None)
    if shutil.which("nvidia-smi"):
        try:
            result = subprocess.check_output([
                "nvidia-smi", "--query-gpu=name,memory.total,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits"], timeout=3, text=True)
            data["gpu"] = parse_devices(result)
        except (OSError, subprocess.SubprocessError):
            pass
    # Read host RAM after the optional, potentially slow GPU query.
    mem = psutil.virtual_memory()
    data.update(total_mb=mem.total//2**20, free_mb=mem.available//2**20,
                sampled_at=time.time())
    return data

def runtime_version():
    try:
        return metadata.version("llama-cpp-python")
    except metadata.PackageNotFoundError:
        return None


def identity(row):
    path = Path(row["file"])
    stat = path.stat()
    return dict(model_id=row["model_id"], family=row["family"], parameters_b=row["parameters_b"],
                bits=row["bits"], id=row["id"], digest=row["sha256"], context=row["context"],
                format=row["format"], revision=row["revision"], size=stat.st_size,
                mtime_ns=stat.st_mtime_ns, runtime=runtime_version(), device="cpu")


PROFILE = "cpu-template-v2"
HOST_RESERVE_MB = 512


def valid_peak(value):
    return type(value) in (int, float) and 0 < value < 2**40


def calibrated_ram(floor, peak):
    return max(floor, math.ceil(peak * 1.15))


def bank(path=None, *, preflight=False):
    try:
        validated = json.loads((LOCAL/"approved.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        validated = {}
    if not isinstance(validated, dict):
        validated = {}
    rows = registry.load(extensions=LOCAL/"registry.d", include_installed=True) if path is None else registry.load(path)
    for r in rows:
        p = Path(r["file"])
        r["ready"], r["state"] = False, "missing"
        if p.is_file():
            with p.open("rb") as f:
                header_ok = f.read(4) == b"GGUF" and p.stat().st_size > 1024
            r["ram_mb"] = max(r["ram_mb"], p.stat().st_size//2**20 + 256)
            r["identity"] = identity(r)
            record = validated.get(r["id"])
            approved = (isinstance(record,dict) and record.get("identity") == r["identity"]
                        and r["identity"]["runtime"] is not None
                        and record.get("profile") == PROFILE and valid_peak(record.get("peak_mb")))
            if approved:
                r["ram_mb"] = calibrated_ram(r["ram_mb"], record["peak_mb"])
            r["ready"] = header_ok and (preflight or approved)
            r["state"] = "invalid" if not header_ok else "verified" if approved else "needs smoke test"
    return rows

def signature(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()

def analyze(prompt, context="", limit=64, difficulty=0, history=None):
    if not prompt.strip() or not 1 <= limit <= 1024 or difficulty not in range(4):
        raise ValueError("Check prompt, output budget or difficulty")
    text = (context + "\n\n" if context else "") + prompt
    task = next((i for i, rule in enumerate(RULES, 1) if re.search(rule, prompt, re.I)),
                5 if context else 0)
    # Conservative byte bound reserves space for the chat template.
    size = len(text.encode()) + sum(len(m['content'].encode()) + 32 for m in history or [])
    level = difficulty or (3 if task in (3,4) or size > 1000 else 2 if task else 1)
    return dict(text=text, history=history or [], task=TASKS[task], approx_tokens=(size+2)//3,
                signals=describe(prompt,context,history or [],limit),
                context_bytes=len(context.encode()), required=size+limit+96,
                limit=limit, difficulty=difficulty, level=level)

def budget(hw, cap=None):
    free, total = hw.get("free_mb"), hw.get("total_mb")
    if not valid_peak(total) or not valid_peak(free) or free > total:
        return 0
    return max(0, min(free - HOST_RESERVE_MB, total if cap is None else cap))

def feasible(row, a, hw, cap=None):
    return (row["ready"] and row.get("device", "cpu") == "cpu"
            and not row.get("vram_mb", 0) and row["context"] >= a["required"]
            and row["ram_mb"] <= budget(hw, cap))

def features(a, hw, cap=None):
    return [int(a["task"] == t) for t in TASKS] + [
        a["approx_tokens"], a["context_bytes"], a["limit"], a["difficulty"],
        budget(hw, cap), hw["cpu_pct"]]

def rank(rows, a, hw, cap=None, preferred=None, preferred_model=None):
    target = [0,4,8,16][a["level"]]
    if hw.get("cpu_pct", 0) >= 85:
        target = min(target, 4)
    return sorted([r for r in rows if feasible(r,a,hw,cap)],
                  key=lambda r: (r.get("model_id") != preferred_model if preferred_model else False,
                                 r["id"] != preferred, abs(r["bits"]-target),
                                 r.get("model_id") != registry.BASE, r["ram_mb"], r["id"]))

class WorkerFailure(RuntimeError):
    """Fixed messages are safe to include in request traces."""


def verify_generation(row, result):
    if not isinstance(result, dict) or not isinstance(result.get("answer"), str):
        raise WorkerFailure("Malformed worker response")
    if (result.get("executed_model_id") != row["model_id"]
            or result.get("executed_id") != row["id"] or result.get("executed_digest") != row["sha256"]
            or result.get("executed_format") != row["format"]):
        raise WorkerFailure("Worker identity mismatch")
    if not result["answer"].strip():
        raise WorkerFailure("Empty generation")


def stop_worker(child):
    # Windows virtual environments can launch Python through a redirector.
    try:
        descendants = psutil.Process(child.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        descendants = []
    if child.poll() is None:
        child.kill()
    for proc in reversed(descendants):
        try:
            proc.kill()
        except psutil.NoSuchProcess:
            pass
    child.wait()
    if psutil.wait_procs(descendants, timeout=3)[1]:
        raise WorkerFailure("Worker cleanup failed")


def execute(row, a, worker=None, timeout=180, *, gpu_python=None, sample=None, followup=None):
    start = time.perf_counter()
    peak = 0
    cpu = 0
    def message(item):
        return dict(text=item["text"], history=item.get("history", []), limit=item["limit"])
    request = dict(config=row, gpu=gpu_python is not None, **message(a))
    if followup is not None:
        request["followup"] = message(followup)
    payload = json.dumps(request).encode()
    # Files avoid deadlock if native runtime logs or output fill pipe buffers.
    import tempfile
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        src.write(payload)
        src.seek(0)
        command = [str(gpu_python or sys.executable)]
        command.extend(["-m", "aqos.worker"] if worker is None else [worker])
        with subprocess.Popen(command, stdin=src,
                              stdout=out, stderr=err) as child:
            try:
                proc = psutil.Process(child.pid)
                while child.poll() is None:
                    if sample is not None:
                        sample()
                    if time.perf_counter()-start >= timeout:
                        raise WorkerFailure("Timeout")
                    if psutil.virtual_memory().available < 256*2**20:
                        raise WorkerFailure("Low system memory")
                    try:
                        peak = max(peak, proc.memory_info().rss)
                        times = proc.cpu_times()
                        cpu = times.user + times.system
                    except psutil.NoSuchProcess:
                        pass
                    time.sleep(.025)
            finally:
                if child.poll() is None:
                    stop_worker(child)
            if child.returncode:
                err.seek(0)
                reason = "Install llama-cpp-python" if b"No module named 'llama_cpp'" in err.read() else "Check GGUF and runtime"
                raise WorkerFailure(reason)
            if gpu_python is not None:
                err.seek(0)
                if not re.search(rb"offloaded [1-9][0-9]*/[0-9]+ layers to GPU", err.read()):
                    raise WorkerFailure("GPU offload not confirmed")
            out.seek(0)
            try:
                result = json.load(out)
            except ValueError:
                raise WorkerFailure("Malformed worker response") from None
    verify_generation(row, result)
    if followup is not None:
        verify_generation(row, result.get("warm"))
        cold = result.pop("cold_done")
        end = result.pop("warm_done")
        if not start < cold < end <= time.perf_counter():
            raise WorkerFailure("Inconsistent worker clock")
        result.update(cold_s=cold-start, release_s=time.perf_counter()-end)
    if gpu_python is not None and result.get("device") != "cuda":
        raise WorkerFailure("GPU device mismatch")
    for key in ("worker_peak_bytes", "worker_cpu_s", "tokens", "first_s", "generation_s",
                "tokens_s", "load_s", "verification_s"):
        if key in result and (type(result[key]) not in (int, float) or not 0 <= result[key] < 2**63):
            raise WorkerFailure("Invalid worker metrics")
    elapsed = time.perf_counter()-start
    peak = max(peak, result.pop("worker_peak_bytes", 0))
    cpu = max(cpu, result.pop("worker_cpu_s", 0))
    return dict(result, elapsed_s=elapsed, peak_mb=peak/2**20, cpu_pct=100*cpu/elapsed)

def log(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=True)+"\n")

def route(request, choose=lambda *_: None, run=execute, probe=hardware, registry=bank, *, trace_path=None, policy=None):
    start = time.perf_counter()
    request = dict(request)
    exact = request.pop('variant_id', None)
    preferred_model = request.pop('preferred_model', None)
    if exact is not None and preferred_model is not None:
        raise ValueError("Choose either variant_id or preferred_model")
    a = analyze(**request)
    rows, hw = registry(), probe()
    preferred = exact if exact is not None else choose(rows, features(a,hw))
    if exact is not None:
        rows = [r for r in rows if r['id'] == exact]
    candidates = rank(rows,a,hw,preferred=preferred,preferred_model=preferred_model)
    decision = policy(candidates,a,hw) if policy and exact is None and preferred_model is None else None
    if decision and decision["status"] == "applied":
        candidates.sort(key=lambda r:r["id"] != decision["variant"])
    event = dict(timestamp=time.time(), request_id=uuid.uuid4().hex, hardware=hw,
                 initial_choice=candidates[0]["id"] if candidates else None,
                 initial_model=candidates[0]["model_id"] if candidates else None,
                 preferred_model=preferred_model, variant_id=exact,
                 analysis={k:v for k,v in a.items() if k not in ("text", "history")},
                 preferred=preferred, attempts=[], router_s=time.perf_counter()-start)
    if decision:
        event["adaptive"] = decision
    tried = set()
    for row in candidates:
        if row["id"] in tried:
            continue
        tried.add(row["id"])
        attempt = {"id":row["id"], "model_id":row["model_id"], "attempt":len(tried)}
        event["attempts"].append(attempt)
        current = probe()
        attempt.update(available_mb=budget(current), required_mb=row["ram_mb"],
                       sampled_at=current.get("sampled_at"))
        if not feasible(row,a,current):
            attempt.update(status="skipped", skipped=True, error="Insufficient RAM at launch")
            continue
        attempt_start = time.perf_counter()
        try:
            if decision and decision.get("variant") == row["id"] and decision["target"] == "cpu":
                result = run(row,a,force_cpu=True)
                if result.get("device") != "cpu":
                    raise WorkerFailure("CPU device mismatch")
            else:
                result = run(row,a)
            verify_generation(row, result)
        except (OSError, RuntimeError, ValueError, psutil.Error) as exc:
            reason = str(exc) if isinstance(exc, WorkerFailure) else "Worker failed"
            attempt.update(status="failed", error=reason)
            attempt["elapsed_s"] = time.perf_counter()-attempt_start
            if reason == "Worker cleanup failed" or isinstance(exc, psutil.Error):
                break
            continue
        attempt.update(status="verified", executed_id=result["executed_id"])
        attempt["elapsed_s"] = time.perf_counter()-attempt_start
        answer = result["answer"]
        result = {k:v for k,v in result.items() if k in (
            "finish_reason", "truncated", "output_limit", "device", "content_tokens", "history_tokens", "current_tokens", "measurement_s", "gpu_error", "runtime_version", "executed_model_id", "architecture", "chat_format", "trained_context", "template_sha256",
            "executed_id", "executed_digest", "executed_format", "tokens", "load_s",
            "verification_s", "first_s", "generation_s", "tokens_s", "elapsed_s", "peak_mb", "cpu_pct")}
        event.update(selected=row["id"], selected_model=row["model_id"],
                     crossed_model=row["model_id"] != event["initial_model"], metrics=result, total_s=time.perf_counter()-start)
        log(trace_path or LOCAL/"requests.jsonl",event)
        return dict(event, answer=answer)
    event.update(error="No usable variant. Check models, memory and context length.",
                 total_s=time.perf_counter()-start)
    log(trace_path or LOCAL/"requests.jsonl",event)
    return event
