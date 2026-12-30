# C15 validation comparisons

Use one complete [paired study](STUDY.md) directory containing inputs.json and trials.jsonl. Stop the inference server during data collection. The offline report needs the Python dependencies in requirements.txt and no model downloads.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
$run = "local/studies/REPLACE_WITH_RUN_ID"
& $python -m benchmarks.comparison_report $run
~~~

Read comparison.md first. Inspect comparison.json for per-task metrics, selected IDs, missing outcomes and paired intervals. Rerunning replaces those two derived reports. The command never loads a model for inference, promotes a policy or evaluates the private test prompts.

## Study boundaries

Use the complete public v2 pilot or frozen development set. The expanded study schedules 140 cases × 3 repetitions × 16 configurations. Only 28 validation prompts in 14 families contribute to the comparisons. The remaining 112 prompts train the models. A missing record, duplicate case/repetition, incompatible device, changed admission list or inconsistent identity stops analysis. Explicit skips and failures remain in the audit and in the denominator. A run without enough training coverage cannot fit all predictors.

Run this separately for each inventory, host and measurement condition. Do not pool v1, v2, legacy CPU replay, switching probes, pressure probes or synthetic fixtures. A complete file cannot establish that measurements are authentic. Keep reports with the raw study and record fixture provenance separately.

## Policies and ablations

| Policy | Inputs and interpretation |
| --- | --- |
| fixed/ID | One installed model, precision and device. A blocked choice is infeasible. |
| heuristic | First admitted configuration under the original CPU and CUDA ordering. |
| tree/learned | Existing depth-four tree with the heuristic fallback. |
| tree/prompt_only | Tree trained without CPU load and available RAM. |
| tree/resource_only | Tree trained on CPU load and available RAM alone. |
| tree/no_difficulty | Tree trained without explicit difficulty. |
| adaptive_balanced | Primary comparison, fixed before replay. |
| adaptive_quality and adaptive_latency | Alternative objective weights for exploratory comparisons. |
| without_load_features | Refit the predictors with host and GPU telemetry masked at fit and decision time. The optimizer still uses current memory pressure and mandatory admission checks. |
| without_user_difficulty | Refit without user difficulty. Constant difficulty cannot demonstrate its value. |
| without_memory_cost, without_latency_cost and without_risk_cost | Remove one objective term at a time and rerank the same admitted options. |

All policies share admission and use first choices only. Restricted trees use the first eligible ID in alphabetical order if their choice is infeasible, avoiding extra input signals from heuristic ranking. Inspect different_choices before interpreting an unchanged score. A constant failure predictor cannot establish predictive accuracy for failures.

## Reading the report

The evaluation score uses the existing cold study formula, quality minus 0.2 times capped seconds / 30 and 0.1 times capped peak MiB / 2048. An infeasible, skipped or failed first choice receives score −1 and quality zero. The JSON distinguishes these outcomes. Pooled means weight slots equally. Timing, throughput and memory summaries describe successful choices and include sample counts. Missing process VRAM stays unavailable.

Each paired delta subtracts the comparison policy from balanced AQOS on the same request and repeat. Positive quality or score favors AQOS. Negative latency, RAM or miss rate favors AQOS. Timing and memory deltas use joint successes only. Average differences within group_id first. Then resample the group means with replacement 2,000 times using seed 42. The interval uses the 2.5th and 97.5th percentiles. Fewer than two groups yields no interval. Models remain fixed during resampling. The intervals do not cover training variability, multiple comparisons or the selection of the strongest observed baseline.

Report regressions and intervals spanning zero. Validation results alone cannot justify final claims. Live retry outcomes, routing overhead and refusal rates require separate evidence.

## Optional switching sensitivity

For a same-host [switching experiment](EXPERIMENTS.md), append `--events local/switching/RUN_ID/events.jsonl --current q4@cpu`. The report counts changes in balanced choices with versus without the hypothetical resident adjustment. Confirm that the source host and profiles match. Digest, runtime and both prompt orders are checked. Cold measurements cannot establish actual switching savings.
