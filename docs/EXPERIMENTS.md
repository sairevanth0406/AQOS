# Research experiments

Run from the repository root in the pilot environment with chat stopped. These commands do not activate a policy.

## Tokenizer validation

Run each command from the repository root with chat stopped. The checks use the two local llama-cpp-python versions with GPU layers disabled. They verify the development lock and file hashes and stop at the runtime's generation boundary. The recorded prompt length includes all formatting that reached the token generator. The post-load measurement stays outside the routing features.

~~~powershell
.\local\pilot-env\Scripts\python.exe -m benchmarks.tokenizer_check
.\local\gpu-env\Scripts\python.exe -m benchmarks.tokenizer_check
~~~

Each local/tokenizers/RUN/counts.jsonl should contain eight variant records with 140 counts each. Compare the ordered counts across versions. Overhead equals formatted tokens minus separately tokenized content. Estimate error equals approx_tokens minus formatted tokens. Margin equals the admission bound minus the requested output limit and formatted tokens. Reject incomplete runs or negative margins. These rows record case IDs and counts without message text or token IDs. Revalidate after runtime, model, template or history changes.

## Switching

Run `python -m benchmarks.switching --device cpu --variants q4 q8 --repeats 4` and separately repeat with `--device cuda` on an approved host. Use calibrated variants. Review local/switching/RUN/events.jsonl. Four repetitions alternate prompt order and balance both transition directions. Each process handles two independent short prompts with the same loaded model. The timeout covers the pair.

Cold time starts before launching the worker and ends after scoring token counts. Warm time covers the second request inside that process. Release includes serialization, exit and parent polling. Transition time sums previous release and destination cold time. It excludes admission and logging. Never add it to cold latency again. Cold here means a new process, with OS file caching uncontrolled. A skip breaks the transition. Reject partial runs. These short probes do not measure task quality or establish general latency savings.

For the larger cross-family pair repeat the same CPU and CUDA commands with `--variants qwen25-15b-q4 smollm2-1.7b-q4 --repeats 4`. Run one job at a time. For each run require eight complete worker records, two of each prompt order per candidate and two transitions per direction. Report the median of each timing separately by destination. Keep process startup, digest verification and runtime loading in cold latency. A warm request can also benefit from shared prompt prefixes. See [measured results](../SPEC.md#c125-physical-switching-results).

## Resource contention

Use `python -m benchmarks.pressure --variant q4 --device cpu --mode baseline` then repeat with `--mode cpu` or `--mode ram`. CPU runs one helper at roughly half a core for at most 210 seconds. RAM touches 128 MiB after checking headroom. Each invocation tries one fixed pilot training example. Vary the order across repetitions and compare only successful records under local/pressure with the same device, prompt and variant.

For CUDA use `--device cuda` and NVML. Baseline requires less than 20% GPU utilization. For `--mode gpu`, run a repeatable external GPU workload and document it separately. Two pre-launch readings must fall in [20%, 80%). This observes contention, without generating GPU load. Inference itself affects in-flight utilization. Review sampled utilization and free memory before attributing changes to pressure. Keep skipped runs and failures separate from valid comparisons.

### C12.6 Windows reproduction

Stop chat and other benchmarks. Use the calibrated Qwen2.5 0.5B Q4 and pilot knowledge-1 prompt. Run from the repository root with the CUDA 12 toolkit in CUDA_PATH and one NVML-visible GPU. Each invocation writes a separate local/pressure/RUN/trial.jsonl. Record all attempts, including skips.

~~~powershell
$py = ".\local\pilot-env\Scripts\python.exe"
foreach ($mode in 'baseline','cpu','ram','cpu','ram','baseline','ram','baseline','cpu') {
    & $py -m benchmarks.pressure --variant q4 --device cpu --mode $mode
    if ($LASTEXITCODE) { throw "Review incomplete CPU trial" }
}
foreach ($mode in 'baseline','gpu','gpu','baseline','baseline','gpu') {
    if ($mode -eq 'gpu') {
        & $py -m benchmarks.gpu_pressure
    } else {
        & $py -m benchmarks.pressure --variant q4 --device cuda --mode baseline
    }
    if ($LASTEXITCODE) { throw "Review incomplete CUDA trial" }
    Start-Sleep -Seconds 3
}
~~~

The [GPU companion](../benchmarks/gpu_pressure.py) checks baseline eligibility before starting a separate CUDA process. It repeatedly multiplies 1536-square single-precision matrices using cuBLAS for roughly 25 ms then waits 10 ms. After 1.5 seconds of warmup the standard probe enforces both measured load checks. The helper exits on request or after 60 seconds of workload. Reject early exits, incomplete telemetry and out-of-band trials. The helper occupies host resources and device memory too.

Group complete trials by device and condition. Report medians of elapsed_s, first_s, mean_cpu_pct and GPU peak usage where available. Compare free host memory before and at launch within each RAM trial. Keep duty-cycle tuning runs separate. See [the measurements](../SPEC.md#c126-physical-contention-results).

## Offline optimization

Run `python -m benchmarks.predictors RUN_DIR` on a complete study. The predictor report retains the original optimizer and compares balanced, quality and latency profiles on the same validation groups. Ranking uses the original admission list, host limits and CUDA reserves. It subtracts normalized time, pressure-weighted memory use and failure risk from weighted quality. The weights are experimental. Each choice records its terms. Invalid estimates passed into the ranker return the first feasible heuristic choice. No eligible configuration means abstention.

For a separate sensitivity check run `python -m benchmarks.optimizer RUN_DIR EVENTS_FILE --current q4@cpu`. Use the switching events from the same host, runtime and model as the paired replay. Confirm those conditions manually before comparing. The command checks the artifact digest and both prompt orders. It assumes a fixed resident for every eligible validation group, subtracts the median observed cold-minus-warm difference for reuse (floored at zero seconds), and adds release time only for replacement. These short-prompt estimates are hypothetical. Do not treat residence_scenario.json as measured performance or deployment evidence. Neither command changes chat, promotes a policy or trains on held-out answers.

## Versioned predictors

Run `python -m benchmarks.predictors RUN_DIR --export` for a complete paired v2 study. Export rejects skips, errors, GPU warnings and altered split assignments. Review predictor_report.json. The bundle ID is the SHA-256 of the JSON under local/predictors. Files contain fitted numeric trees, feature schema, hardware profiles, inventory and provenance hashes. Keep them private. The exporter checks prediction parity on all observations before writing. The hash checks integrity, not provenance. Use only your own reviewed studies.

A profile qualifies only with zero validation failures, quality at least that of the heuristic and a higher mean score than the heuristic and every fixed configuration. This gate is preliminary. It cannot establish generalization. An empty eligible_profiles list is a valid research outcome. Export never enables routing.

## Adaptive chat

Experimental and disabled by default. Review the validation report, model coverage, task budgets and independent test evidence before use. Do not activate fixture exports. Predictions outside measured request lengths and device loads are extrapolations. Only use the calibrated machine that collected the study.

Stop the server. In PowerShell replace the example ID with the full bundle_id from the local report, select a listed eligible profile and restart.

~~~powershell
$env:AQOS_POLICY_ID = "REPLACE_WITH_64_HEX_DIGITS"
$env:AQOS_POLICY_PROFILE = "balanced"
.\local\pilot-env\Scripts\python.exe -m uvicorn aqos.app:app --host 127.0.0.1 --port 8000
~~~

Only /chat uses this option. The server reads local JSON on each decision. The request cannot supply a model path. Check adaptive.status, adaptive.variant and adaptive.target against selected and metrics.device. Missing or changed predictors, incompatible profiles and uncovered variants preserve the previous routing order. A CPU choice bypasses CUDA. CUDA eligibility is checked again at launch and may fall back to CPU. Later retries follow the original order. /generate remains the independent CPU path. The policy uses cold estimates. It does not keep workers resident.

For rollback, stop the process, remove both variables and restart with the same command.

~~~powershell
Remove-Item Env:AQOS_POLICY_ID, Env:AQOS_POLICY_PROFILE -ErrorAction SilentlyContinue
~~~

Rollback restores the prior chat policy, including any separate local/active.json selection. To switch versions, set a previously reviewed ID and eligible profile before restarting.
