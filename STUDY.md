# Paired inference study

Run from the AQOS root with the API stopped. Start on the Windows NVIDIA laptop where the five variants passed CPU and CUDA preparation. The Intel laptop can run a separate CPU study only after its native runtime is approved. Keep machine results separate.

## Run on the existing RTX 3050 setup

Update the checkout first. Keep the two existing environments, GGUF files and local approvals. Use the CPU environment to orchestrate both workers. The CUDA environment stays separate.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
uv pip install --python $python -r requirements.txt
& $python study.py --devices both --plan
~~~

Require **10 eligible candidates**. A missing profile, stale version, unavailable NVML, high GPU utilization or insufficient memory stops preflight. For changed CPU identities rerun prepare.py. For changed CUDA profiles rerun devices.py in the orchestrator environment after CPU preparation. See [setup](README.md) for the five required artifacts and optional CUDA wheel. Do not lower reserves to make a run pass.

~~~powershell
& $python study.py --devices both --smoke
~~~

Check that all ten entries have one success each. Inspect actual device, executed digest, first content time, peak host memory, token counts and GPU sample count in attempts.jsonl. This confirms execution paths only. It does not compare model quality. If any candidate failed or was skipped, inspect its reason before continuing.

~~~powershell
& $python study.py --devices both --repeats 3
~~~

The command prints a new local/studies directory. Set the following variable to that specific full run, excluding the smoke run.

~~~powershell
$run = "local/studies/REPLACE_WITH_FULL_RUN_ID"
& $python predictors.py $run
~~~

No policy is activated. Preserve inputs.json, attempts.jsonl, trials.jsonl, summary.json and predictor_report.json together. These are local files. Do not commit weights or private traces. A failed or interrupted run is diagnostic evidence. The predictor rejects incomplete paired groups. Never combine training and validation observations from different runs.

## Three-variant CPU alternative

~~~powershell
& $python study.py --devices cpu --variants f16 q8 q4 --plan
& $python study.py --devices cpu --variants f16 q8 q4 --smoke
& $python study.py --devices cpu --variants f16 q8 q4 --repeats 3
~~~

This covers 270 slots. It cannot establish GPU or cross-family performance.

## C12.1 and C12.2 diagnostics

For the targeted eight-slot check, run the following in the CPU orchestration environment.

~~~powershell
& .\local\pilot-env\Scripts\python.exe study.py --devices both --variants smollm2-360m-q8 --cases math-3 math-5 code-3 code-4 --repeats 1
~~~

A diagnostic subset is for inspecting attempts only. Use the full protocol for training. Preserve the v1 run and its manifest. New studies use aqos-pilot-2. Do not pool versions or attribute a quality change to scoring alone when budgets also changed.

| Task | v1 maximum output tokens | v2 maximum output tokens |
|---|---:|---:|
| Knowledge | 12–24 | 32 |
| Context | 12–24 | 48 |
| Reasoning and translation | 12–24 | 64 |
| Math | 12–24 | 96 |
| Summary | 32 | 96 |
| Code | 12–24 | 128 |

Each attempt records budget. Successful generations report output_limit, finish_reason and truncated. A runtime length stop maps to true, stop to false and missing or unfamiliar reasons to null. A length stop indicates a limit was reached, not proof that the answer is wrong. Retokenized output length is not a stopping signal.

strict_quality retains the task-specific v1 rule. quality also accepts a narrow set of complete arithmetic conclusions and case-sensitive output wrappers such as a labeled result, inline literal or plain-text output fence. No code runs. A known length stop disables wrapper credit. A strict match still counts. scoring_method is wrapped when extraction earns credit, otherwise strict. Other tasks keep their original metrics. Utility and predictor targets use quality. Summaries count truncated, unknown_finish and wrapped_matches among successful launches only. Never use these post-generation fields as predictor inputs.

## Measurement contract

- Schema aqos-pilot-2 fixes 30 distinct cases, 23 training and 7 validation, across seven tasks. Cases and candidate order are shuffled with seed 42. One slot is one prompt, repetition, variant and requested device. The paired five-variant run has 900 slots. Infeasible slots are skips. The runner never counts a CPU retry as CUDA.
- Each group stores a common decision snapshot, task hints, context and workload signals. Each attempt gets a fresh admission check. A successful measurement requires matching device, runtime version, file digest, model and variant, plus positive first content time, peak RAM, throughput and content tokens. CUDA also requires positive offload in native logs.
- Total worker latency includes subprocess creation, file verification, loading, generation and measurement. First content time begins before worker verification. Output throughput uses retokenized content. Windows peak working set comes from inside the actual worker. Other platforms use sampled RSS. All memory values use MiB.
- CUDA runs sample NVML before startup and during execution roughly every 25 ms plus query overhead. Record sample count, largest gap and read errors. Device peak includes other processes. Delta from the initial sample can be affected by other workloads. Only worker_vram_peak_mb refers to the worker PID. Where the driver hides this value it remains null. Device estimates remain admission inputs only.
- Predictors use model and format indicators, nominal parameter count, bits, device, workload cues, RAM, CPU load, available VRAM and GPU utilization. Fit on launch snapshots and replay choices with group snapshots. Never use post-generation token counts, observed latency or final memory as inputs. Compare validation error, quality and failure counts alongside utility. The primary score still penalizes host memory only. Measured GPU memory is reported separately.
- Different CPU and CUDA wheel versions confound pure hardware comparisons. Restrict conclusions to the measured runtime combinations. A cold run measures no resident-worker switching. Controlled contention, reviewed final references, independent sealed tests and live optimizer integration remain open.
