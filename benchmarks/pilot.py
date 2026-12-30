"""One-command local CPU pilot. Bootstrap uses only the Python standard library."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "local"
ENV = LOCAL / "pilot-env"
INDEX = "https://abetlen.github.io/llama-cpp-python/whl/cpu"
RUNTIME = "llama-cpp-python==0.3.19"


def verify_response(record, row):
    metrics = record.get("metrics", {})
    if not record.get("answer", "").strip():
        raise ValueError("Empty model answer")
    if (record.get("initial_choice") != row["id"] or record.get("selected") != row["id"]
            or metrics.get("executed_model_id") != row["model_id"]
            or metrics.get("executed_id") != row["id"]
            or metrics.get("executed_digest") != row["sha256"]
            or metrics.get("executed_format") != row["format"]):
        raise ValueError("Expected variant did not execute. Inspect capacity and attempts.")
    if any(not isinstance(metrics.get(k), (int, float)) or metrics[k] <= 0
           for k in ("first_s", "elapsed_s", "peak_mb", "tokens_s")):
        raise ValueError("Missing or invalid performance measurements")


def api_probe(output):
    from fastapi.testclient import TestClient
    from aqos.app import app
    if (LOCAL/"active.json").exists():
        raise ValueError("An active learned selector exists. Use an isolated pilot checkout.")
    with TestClient(app) as client:
        status = client.get("/status")
        status.raise_for_status()
        rows = {r["id"]: r for r in status.json()["bank"]}
        for key, row in rows.items():
            response = client.post("/generate", json={
                "prompt":"What is 2 + 2? Answer with one number.",
                "limit":12, "variant_id":key})
            record = response.json()
            evidence = {k:v for k,v in record.items() if k != "answer"}
            evidence.update(expected=key, http_status=response.status_code)
            with output.open("a", encoding="utf8") as f:
                f.write(json.dumps(evidence)+"\n")
            if response.status_code != 200:
                raise ValueError(f"{key}: HTTP {response.status_code}. Inspect {output}")
            verify_response(record,row)
            print(f"{key} verified via /generate",flush=True)


def run_pilot(args, folder, run=subprocess.run):
    state = {"run":folder.name, "completed":[], "status":"running"}
    path = folder/"summary.json"

    def save():
        tmp = folder/"summary.tmp"
        tmp.write_text(json.dumps(state,indent=2),encoding="utf8")
        tmp.replace(path)

    def step(name, command, timeout=300):
        state["stage"] = name
        save()
        print(f"\n[{name}]",flush=True)
        run([str(a) for a in command], cwd=ROOT, check=True, timeout=timeout)
        state["completed"].append(name)
        save()

    try:
        python = sys.executable
        if args.setup:
            python = ENV / ("Scripts/python.exe" if os.name=="nt" else "bin/python")
            if not python.exists():
                step("create environment",[sys.executable,"-m","venv",ENV])
            if not (ENV/"pyvenv.cfg").exists():
                raise ValueError("Expected an isolated environment in local/pilot-env")
            step("dependencies",[python,"-m","pip","install","-r","requirements.txt"],900)
            step("CPU wheel",[python,"-m","pip","install","--only-binary=llama-cpp-python",
                              "--extra-index-url",INDEX,RUNTIME],900)
        step("diagnostics",[python,"-m","aqos.diagnostics"])
        step("artifacts",[python,"-m","aqos.artifacts"]+(["--download"] if args.download else []),5400)
        step("runtime import",[python,"-m","benchmarks.pilot","--check-runtime"])
        step("smoke profiles",[python,"-m","aqos.prepare"],900)
        step("API identity checks",[python,"-m","benchmarks.pilot","--probe",folder.name],900)
        if args.benchmark:
            bench = folder/"benchmark"
            step("benchmark",[python,"-m","benchmarks.experiment","--repeats","3","--output",bench],86400)
            step("offline predictor replay",[python,"-m","benchmarks.predictors",bench],1800)
        state["status"] = "passed"
    except (subprocess.SubprocessError,OSError,ValueError) as exc:
        state.update(status="failed",error=str(exc))
        print(f"Stopped at {state.get('stage')}: {exc}",file=sys.stderr)
    except KeyboardInterrupt:
        state["status"] = "interrupted"
    finally:
        save()
        display = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
        print("Pilot evidence:", display.as_posix().encode("ascii", "backslashreplace").decode())
    return int(state["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup",action="store_true",help="Create or reuse local/pilot-env and install dependencies")
    parser.add_argument("--download",action="store_true",help="Fetch missing pinned GGUFs, up to 2.44 GB")
    parser.add_argument("--benchmark",action="store_true",help="After smoke checks, collect trials and evaluate predictors")
    parser.add_argument("--probe",help=argparse.SUPPRESS)
    parser.add_argument("--check-runtime",action="store_true",help="Test the native runtime without loading a model")
    args = parser.parse_args()
    os.chdir(ROOT)
    # Child tools may print local paths or model output on legacy Windows consoles.
    os.environ["PYTHONIOENCODING"] = "utf-8"
    if args.check_runtime:
        try:
            from llama_cpp import Llama
        except (ImportError, OSError, RuntimeError) as exc:
            if "WinError 4551" in str(exc):
                print("Windows Application Control blocked a native library (WinError 4551). "
                      "Keep protections enabled. Use an approved runtime or ask the device "
                      "administrator to review the Code Integrity log. Verified weights are reusable.",
                      file=sys.stderr)
                return 1
            raise
        print("llama_cpp runtime imported successfully.")
        return 0
    if args.probe:
        if not args.probe.isdecimal():
            parser.error("Invalid pilot ID")
        api_probe(LOCAL/"pilots"/args.probe/"api.jsonl")
        return 0
    folder = LOCAL/"pilots"/str(time.time_ns())
    folder.mkdir(parents=True)
    return run_pilot(args,folder)


if __name__=="__main__":
    raise SystemExit(main())
