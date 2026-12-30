# AQOS · Adaptive configuration selection for LLM inference

**For the CPU/CUDA pilot, follow the [paired study runbook](STUDY.md).** The original experiment.py remains the independent CPU baseline.

The [30-case study workload](pilot_cases.json) is independent of the legacy 18-case CPU replay. Its [scorer](evaluation.py) preserves strict task scores and recognizes explicit numeric conclusions and literal output wrappers. Other metrics include normalized exact match, ROUGE-L F1 and character F2. See [the v2 study plan](STUDY.md) for task budgets, diagnostic runs and truncation flags. Word order matters for summary overlap. Translation uses the best supplied reference after normalization. Short outputs and single references can be misleading. Never interpret this pilot as an unattended final evaluation or code execution benchmark.

[Architecture diagrams](diagrams/README.md) · [Design and acceptance criteria](DESIGN.md)

[Track progress in SPEC.md](SPEC.md) · [Inspect the configuration bank](bank.json) · [Review benchmark prompts](workload.json)

AQOS registers multiple GGUF model families and variants. The Windows CPU pilot covers Qwen2.5-0.5B-Instruct and optional SmolLM2-360M-Instruct, with a 512 MiB system reserve and one generation at a time. It leaves all KV cache behavior to the inference runtime.

The [C12.3 source](candidate_cases.json) retains the reviewed 140 development prompts and 28 retired examples for audit history. The [development lock](development_lock.json) pins the eligible data and scorer. See the [study instructions](STUDY.md) for preflight and private evaluation boundaries. The original 30-case pilot remains the default.

## Run from the repository root

### Start the local application on Windows

From the project root, run the existing environment directly.

```powershell
.\local\pilot-env\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [AQOS](http://127.0.0.1:8000). Keep the app on loopback with one server process. For a fresh Windows checkout, prepare the CPU environment first. This step installs software only.

```powershell
py -3.12 -m venv local/pilot-env
.\local\pilot-env\Scripts\python.exe -m pip install -r requirements.txt
.\local\pilot-env\Scripts\python.exe -m pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu llama-cpp-python==0.3.19
```

1. Review the CPU, RAM, graphics and storage scan. Rescan after changing workloads. Select recommended restores the suggested set. Clear and individual checkboxes let you choose a subset or alternatives.
2. Check the total before clicking Download and prepare. Existing files are verified and reused. Keep the server running during setup. The locally calibrated optional [Qwen 1.5B Q4](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9) needs 1,117,320,736 bytes. The Windows calibration retained its 2,400 MiB host admission floor.
3. Chat routes only among saved, ready variants. Manage models changes the set without deleting files. New chat clears the tab conversation. Reloading also clears history. The page sends up to 20 recent pairs, and the server may omit older pairs for context capacity.
4. On subsequent launches, AQOS rescans and enters chat when saved selections remain ready. Preferences are local to this installation, shared by browser tabs. No model downloads occur on launch.

| Endpoint | Purpose |
|---|---|
| GET /setup | Hardware, eligibility, suggestions, inventory and selection |
| POST /setup | Explicit selected IDs as `{"ids":["q4"]}` with header `X-AQOS-Action: install` |
| GET /setup/job | Current job state and progress |
| POST /chat | Prompt and alternating user/assistant history, limited to saved selection |
| GET /status and POST /generate | Independent diagnostics and CPU research controls |

### Optional Windows CUDA chat worker

The verified laptop uses a separate Python 3.12 CUDA worker. Do not replace the CPU environment. To reproduce on a compatible NVIDIA machine with uv installed, use the following commands after CPU calibration.

```powershell
uv venv --python 3.12 local/gpu-env
uv pip install --python local/gpu-env/Scripts/python.exe --only-binary :all: --index https://abetlen.github.io/llama-cpp-python/whl/cu121 llama-cpp-python==0.3.4 psutil
.\local\pilot-env\Scripts\python.exe devices.py
```

Chat uses validated profiles from local/gpu-profiles.json when a single NVIDIA GPU has sufficient free VRAM and load below 80%. Missing profiles or telemetry leave CPU execution available. CUDA 0.3.4 and CPU 0.3.19 use different runtime versions. VRAM allowances are estimates. Speed and accuracy gains have not been established. See [the design](DESIGN.md) for exact rules.

For a larger model, follow the [targeted calibration procedure](STUDY.md#c124-targeted-calibration-on-windows). Use the same installed IDs with both calibration commands to preserve unrelated valid profiles.

The [expanded inventory](STUDY.md#c124b-expanded-inventory) adds SmolLM2 1.7B Q4 and Q8. Both passed Windows CPU and CUDA execution checks. Run `study.py --dataset candidate --devices both --expanded --plan` with the pilot Python environment to check all 16 configurations without inference. The five-variant default remains unchanged.

### First real CPU pilot on Windows

If Windows Application Control blocks a DLL (WinError 4551), keep security settings in place. Check the installation independently with `local\pilot-env\Scripts\python.exe pilot.py --check-runtime`. Request a policy review or an approved runtime from your administrator. To download and verify the three GGUF files independently, run `python artifacts.py --download`. A progress percentage only tracks transfer. Wait for the final verification message. No inference is attempted by that command.

Close memory-heavy applications first. In PowerShell, use 64-bit Python 3.13 and run

```powershell
python pilot.py --setup --download
```

This creates or reuses local/pilot-env, installs dependencies and the pinned llama-cpp-python 0.3.19 CPU wheel, then fetches missing official weights (about 2.44 GB total). It verifies all three files, runs the preparation smoke tests and sends one request per registered variant through the FastAPI in-process test client. Every registered variant must match the exact request, final selection and worker identity. Optional catalog files must be installed separately before the pilot. An existing active selector stops this baseline check. This tests routing and execution, not answer quality, the browser or a live network server.

Each attempt writes local/pilots/RUN_ID/summary.json. The API stage writes api.jsonl without prompts or generated answers. If setup stops, fix the reported stage and rerun the command. Existing files are checked again rather than overwritten. Omit --download for pre-staged files. Without --setup the launcher uses your current Python environment.

After a successful pilot, use `python pilot.py --setup --benchmark` for three repeats and offline predictor replay. The number of cold generations scales with the installed inventory and feasible variants. Results appear in the run's benchmark directory. The launcher never promotes a policy.

### Development environment

Use Python 3.11–3.13 and PowerShell. The UI and tests work without weights. Generation requires llama-cpp-python and local GGUF files.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python diagnostics.py
python -m unittest -v
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 or /docs. GET /status lists file availability and current hardware. POST /generate accepts JSON such as `{"prompt":"Calculate 17+29","context":"","difficulty":0,"limit":32}`. Difficulty 0 means automatic, 1–3 mean easy through hard. A missing configuration returns 503 with the decision trace. Concurrent requests receive 429. Keep the unauthenticated server on loopback.

## Validate a specific variant

Pass `"variant_id": "smollm2-360m-q4"` to POST /generate to require that precise variant. An unavailable or failed pin returns 503 without substitution. Omit the field for automatic routing. After installing weights, run `python pilot.py` in the project environment. The v2 profile measures short and long prompts and records the embedded chat template digest, runtime chat format, architecture and training context. The short and long calibration prompts also record strict exact-answer checks against 4. These are diagnostic and do not establish quality. The context check uses the pinned llama-cpp-python 0.3.19 model binding.

## Cross-model selection

For CPU experiments, send `"preferred_model": "smollm2-360m-instruct"` to /generate. A preference permits fallback to other models when necessary. An exact variant pin does not. Sending both returns 422. Automatic selection keeps Qwen first at equal precision. Inspect initial_model, selected_model and crossed_model in the trace.

Run `python crosscheck.py` in the project environment after installing and calibrating all five variants. It uses real inference with simulated RAM drops and a forced timeout. Results stay under local/pilots. This checks execution only. Both SmolLM2 variants answered the longer calibration question incorrectly on the test laptop.

## Reading fallback traces

Compare `initial_choice` with `selected` and `metrics.executed_id`. A successful fallback changes the initial choice while the selected and executed IDs match. Each eligible variant gets one routing attempt with a fresh RAM check. Chat can retry a failed CUDA worker once on CPU within that attempt. A skipped attempt launched no worker. A failed attempt produced no accepted answer. A verified attempt ends the search. If none succeeds, inspect `attempts` in the HTTP 503 response or local/requests.jsonl. The default 180-second timeout applies to each worker separately.

## Model storage

Run `python storage.py` or inspect `/status` for byte counts. The default model budget is 10 GiB and the free disk reserve is 2 GiB. Set `AQOS_MODEL_BUDGET_MIB` and `AQOS_DISK_RESERVE_MIB` in MiB to override them. The entire models directory counts, including unregistered and temporary files. Each download must fit both limits before transfer. Installation renames the staged file on the same volume. Existing models remain usable over budget. Run one installer at a time.

## Register additional local variants

From the repository root, run `local\pilot-env\Scripts\python.exe registry.py` to inspect the inventory. The same information is available in `GET /status` under `bank` and `unregistered_gguf`. Discovery scans the models directory without downloading weights.

1. Keep the baseline entries in `bank.json`. Place additional GGUF files under `models/`.
2. Create a JSON array in `local/registry.d/<model-name>.json`. Use the fields in [bank.json](bank.json) as a template. Each row needs a globally unique `id`, a unique project-relative `file`, the publisher revision and a trusted lowercase SHA-256 digest. Use lowercase letters, digits, dots, underscores or hyphens for IDs.
3. Group related precisions under one `model_id` with the same `family` and `parameters_b`. Give different parameter sizes separate model IDs. Set `bits`, `format`, `context` and `ram_mb` for each variant. Omit runtime fields such as `ready`, `state` and `identity`.
4. Inspect the registry again. Invalid or conflicting manifests stop registry loading. After checking compatibility, run `prepare.py` in the project environment to verify and calibrate registered files. Rerun preparation after upgrading from C9 because the calibration identity now includes model metadata.

The default downloader retains the three Qwen files. Use `python artifacts.py --all --download` to include the optional Qwen 1.5B Q4 and both [SmolLM2-360M-Instruct GGUFs](https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/tree/7be6f65f1db715fe5dc5a4634c0d459b4eed42ec) or `python artifacts.py --id smollm2-360m-q4 --download` for one. Omit --download to verify offline. Installed catalog entries join the bank automatically. Do not duplicate them in local manifests.

## Prepare weights offline

For the CPU pilot, use the official [Qwen GGUF release](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67). The bank pins three SHA-256 digests. A source build of llama-cpp-python on Windows may require CMake and MSVC. Run these commands from the repository root in the project environment.

~~~powershell
python -m pip install llama-cpp-python
python artifacts.py --download
python prepare.py
~~~

Only the explicit download command retrieves weights (about 2.44 GB). Use --id q4 for a single file. The installer stages each artifact on the destination volume, uses Windows rename or POSIX hard links and never overwrites existing files. For offline use, place the matching files at the paths in bank.json and run python artifacts.py without flags. Verify the model license before redistribution. Weights and logs stay local.

Review local/validation.jsonl for smoke test results. The memory estimates are provisional. Do not start the full benchmark until all variants pass. A locally requantized file has a different identity and needs its own reviewed bank and calibration.

## What happens during inference

The analyzer uses keyword rules, a token estimate and a conservative UTF-8 byte bound with 96 tokens reserved for template overhead. This may reject inputs a tokenizer could fit. The selector filters by context, file availability and RAM. The heuristic targets Q4, Q8 or F16 by difficulty. A promoted tree can override that preference within the feasible set. Model file or registry changes invalidate the learned preference.

Each attempt rechecks available memory and launches a fresh worker. A valid header alone cannot enable serving. Run prepare.py after changes to the model or runtime. It replaces local/approved.json with successful smoke checks and reserves at least 115% of measured worker peak RSS. C8 requires a fresh preparation run for older approvals. It measures a short prompt and a longer prompt, uses the larger peak with 15% headroom, and keeps the registry and file-size floors. Admission leaves 512 MiB available for the host. The CPU worker rejects GPU configurations. The worker verifies SHA-256 before loading, records verification time separately and exits after one response. The parent rejects mismatched artifact reports. This is local consistency checking, not independent hardware attestation.

Cold-start timing includes verification, loading and process overhead. The parent samples worker RSS about every 25 ms, so brief peaks can be missed. First content time starts inside the worker before verification. Throughput uses retokenized output and includes prompt evaluation. Worker CPU percentage can exceed 100 across cores. GPU data is informational only. Logs under local/requests.jsonl omit raw user text and answers.

## Benchmark and retrain

**Option A.** The Qwen files are pretrained and frozen. AQOS trains its own routing models using local benchmark outcomes. The commands below require successful model setup. No pretrained selector or external predictor is downloaded.

After `python experiment.py --repeats 3`, pass its printed run directory to `python predictors.py local/RUN_ID` (replace RUN_ID). This fits four gradient-boosted estimators in memory and writes predictor_report.json alongside the trials. The report includes per-candidate estimates, validation errors, constant targets, policy scores and first choices. The optimizer is offline only. It does not change the serving policy. Switching cost is included in cold latency.

Use distinct train and validation splits. The 18-case pilot uses the original six held-out examples for validation and has no sealed final set. Old runs labeled only train/test are unsuitable for this trainer. Add a common group_id to related cases. The pilot skips test groups and rejects split overlap. Do not use the pilot for research claims.

Stop other inference workloads. Run `python experiment.py --repeats 3`. Results go in a timestamped local directory with inputs.json, trials.jsonl, candidate.json and report.json. Review failures before trying `python experiment.py --repeats 3 --promote`, which runs a new experiment and gates that run. Repeat offline after changing calibration or workload. Remove local/active.json to revert to heuristic routing.

The starter set has 12 training cases and six held-out cases across six task types. Each runs with normal resources and a simulated budget equal to the smallest registered footprint. The budget filters eligible variants, without creating actual memory pressure. Trials randomize feasible execution order. Summary quality uses token overlap F1. Other answers use case-insensitive word sequence match, including code-output questions. Review punctuation-sensitive answers manually.

Score = quality − 0.2 × min(seconds / 30, 1) − 0.1 × min(peak MiB / 2048, 1). Failures and infeasible static choices score −1. These are initial research weights. Training labels maximize mean score per training case and budget. The depth-four Gini tree is stored as JSON. Replay compares first choices with static policies, the heuristic and two trees excluding hardware or user difficulty. Feasibility checks remain active. Timing averages cover successful trials only. Replay excludes router overhead and retries, which are recorded separately for live requests.

Promotion requires a higher score than every static policy and the heuristic, no failures and quality at least equal to the heuristic. Held-out cases used for promotion are validation data. Reserve a larger untouched test set before making research claims. The small starter set and synthetic test fixtures cannot establish a performance gain.

## Verification

Run `python -m unittest -v` for offline checks. For the optional HTTP integration test, set `$env:AQOS_HTTP_TEST='1'` first on a host supporting local socket pairs. Tests use fixture responses and never download weights. The tracking document distinguishes implementation checks from actual model results.
