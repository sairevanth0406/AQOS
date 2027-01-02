# Paired inference study

Run from the AQOS root with the API stopped. Start on the Windows NVIDIA laptop where the five variants passed CPU and CUDA preparation. The Intel laptop can run a separate CPU study only after its native runtime is approved. Keep machine results separate.

## Run on the existing RTX 3050 setup

Update the checkout first. Keep the two existing environments, GGUF files and local approvals. Use the CPU environment to orchestrate both workers. The CUDA environment stays separate.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
uv pip install --python $python -r requirements.txt
& $python -m benchmarks.study --devices both --plan
~~~

Require **10 eligible candidates**. A missing profile, stale version, unavailable NVML, high GPU utilization or insufficient memory stops preflight. For changed CPU identities rerun `& $python -m aqos.prepare`. For changed CUDA profiles rerun `& $python -m aqos.devices` in the orchestrator environment after CPU preparation. See [setup](../README.md) for the five required artifacts and optional CUDA wheel. Do not lower reserves to make a run pass.

~~~powershell
& $python -m benchmarks.study --devices both --smoke
~~~

Check that all ten entries have one success each. Inspect actual device, executed digest, first content time, peak host memory, token counts and GPU sample count in attempts.jsonl. This confirms execution paths only. It does not compare model quality. If any candidate failed or was skipped, inspect its reason before continuing.

~~~powershell
& $python -m benchmarks.study --devices both --repeats 3
~~~

The command prints a new local/studies directory. Set the following variable to that specific full run, excluding the smoke run.

~~~powershell
$run = "local/studies/REPLACE_WITH_FULL_RUN_ID"
& $python -m benchmarks.predictors $run
~~~

No policy is activated. Preserve inputs.json, attempts.jsonl, trials.jsonl, summary.json and predictor_report.json together. These are local files. Do not commit weights or private traces. A failed or interrupted run is diagnostic evidence. The predictor rejects incomplete paired groups. Never combine training and validation observations from different runs.

## Three-variant CPU alternative

~~~powershell
& $python -m benchmarks.study --devices cpu --variants f16 q8 q4 --plan
& $python -m benchmarks.study --devices cpu --variants f16 q8 q4 --smoke
& $python -m benchmarks.study --devices cpu --variants f16 q8 q4 --repeats 3
~~~

This covers 270 slots. It cannot establish GPU or cross-family performance.

## C12.4 targeted calibration on Windows

Use the pilot Python environment from the repository root. Check storage and available RAM before downloading. The first expansion is the optional Qwen2.5 1.5B Q4_K_M catalog entry (1,117,320,736 bytes). Run these commands in order and stop on any nonzero exit. CUDA requires the separate GPU environment. No step changes the saved chat selection or promotes a policy.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
$id = "qwen25-15b-q4"
& $python -m aqos.artifacts --id $id --download
& $python -m aqos.prepare --variants $id
& $python -m aqos.devices --variants $id
& $python -m benchmarks.study --dataset candidate --devices both --variants $id --cases c123-math-01-b c123-context-01-b --repeats 1
& $python -m benchmarks.study --dataset candidate --devices both --variants f16 q8 q4 smollm2-360m-q4 smollm2-360m-q8 $id --plan
~~~

The selected CPU check measures short and longer cold generations. CUDA checks actual offload and uses a conservative allowance of file MiB rounded down plus 1,024 MiB, with another 512 MiB required free. Inspect both profiles and the four training attempts for device, identity, finish reason, omissions and errors. NVML device usage includes other processes. Keep calibration separate from estimates of quality and speed. The default study still uses five variants. Only the explicit expanded plan includes the sixth.

### C12.4b expanded inventory

The explicit `--expanded` option selects the original five variants, Qwen2.5 1.5B Q4 and SmolLM2 1.7B Q4 and Q8. It cannot be combined with `--variants`. Missing or ineligible configurations block preflight. The default five-variant study remains available for historical comparison.

The two files from [the pinned SmolLM2 conversion](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/1f03464768bfcc0319fc50da8ff5fb20b6417ba2) require 2,876,024,768 bytes combined. The installer checks SHA-256 and exact sizes against config/catalog.json. Use the same setup and stop on any error. The diagnostic command executes eight training slots. The last command only plans the expanded study.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
$ids = @("smollm2-1.7b-q4", "smollm2-1.7b-q8")
foreach ($id in $ids) {
    & $python -m aqos.artifacts --id $id --download
    if ($LASTEXITCODE) { throw "Artifact verification failed for $id" }
}
& $python -m aqos.prepare --variants @ids
if ($LASTEXITCODE) { throw "CPU calibration failed" }
& $python -m aqos.devices --variants @ids
if ($LASTEXITCODE) { throw "CUDA calibration failed" }
& $python -m benchmarks.study --dataset candidate --devices both --variants @ids --cases c123-math-01-b c123-context-01-b --repeats 1
if ($LASTEXITCODE) { throw "Diagnostic run failed" }
& $python -m benchmarks.study --dataset candidate --devices both --expanded --plan
~~~

Inspect attempts for skips and device mismatches even when the process exits successfully. For new study manifests the predictor uses feature_family to combine the two Qwen sizes under Qwen2.5 while preserving parameters_b. Older manifests retain their original family encoding. Refit predictors on the new inventory and keep historical runs separate.

## C12.7e pause and resume

Run `1798718728109257700` has a verified checkpoint after group 220. The following resume command continues the full 6,720-slot study. For the separate 298-target plan, see [C12.7f](#c127f-reduced-coverage-study). Keep `local/studies/1798718728109257700/`, `local/checkpoints/1798718728109257700/`, both Python environments, model files and calibration profiles on this laptop. Git does not store the checkpoint. Reconnect AC power and check the power and fan settings after reboot.

Open PowerShell. The optional `verify` command checks the saved run without starting workers. The `resume` command repeats verification, checks live memory, GPU eligibility and NVML, then continues in the foreground. Keep its window open.

~~~powershell
Set-Location -LiteralPath "$HOME\Documents\major-project"
.\local\pilot-env\Scripts\python.exe -B -m benchmarks.checkpoint verify 1798718728109257700
.\local\pilot-env\Scripts\python.exe -B -u -m benchmarks.checkpoint resume 1798718728109257700
~~~

To pause primary collection again, use a second PowerShell window while groups are still being collected.

~~~powershell
Set-Location -LiteralPath "$HOME\Documents\major-project"
.\local\pilot-env\Scripts\python.exe -B -m benchmarks.checkpoint pause 1798718728109257700
~~~

**Wait for the first window to print `Paused safely after group ...` and return to the prompt before shutting down.** The request allows the active 16-slot group to finish. The runner flushes both logs, checks the complete sequence and writes `paused.json` atomically. The command is for primary collection only. If the last group finishes, allow the audit and selective retry pass to finish.

The runner checks saved file hashes, trial and attempt agreement, the seeded order including past shuffles, frozen cases, budgets, scorer, runtimes, profiles and model checksums. It appends only the remaining groups and logs session boundaries in `events.jsonl`. A temporary resource blocker leaves the checkpoint intact. Free resources and run the same resume command again. An unexpected shutdown, stale lock, incomplete group or changed file requires inspection. Keep all records intact and avoid force-stopping, deleting locks, trimming logs or launching a second study.

## C12.7f reduced coverage study

The [completed C12.7f audit](../SPEC.md#c127f-reduced-coverage-study) covers all 298 targets for run `1798718728109257700`. Its original C12.7 source remains paused at group 220. **Do not continue the initial reduced queue for this run.** The generic `benchmarks.reduced report` command reads the first pass only. Its 76 pending targets and one interruption were subsequently addressed through the separate CPU-limited collection.

On the collection laptop, use the following offline audit from the repository root. It verifies the frozen source, both retry histories and the single-core worker records. It refreshes `final_analysis.json` without launching inference. The run-specific script and data are in the Git-ignored local directory.

~~~powershell
Set-Location -LiteralPath "$HOME\Documents\major-project"
$python = ".\local\pilot-env\Scripts\python.exe"
$run = "1798718728109257700"
& $python -B ".\local\reduced\$run\final_analysis.py"
~~~

Keep `coverage.json` as the initial pass history, `retry-0221/` as the interrupted thermal retry, and `cpu-limited/coverage.json` as the final coverage record. The latter includes the recovery in `cpu-limited/power-retry-0005/`. The local audit preserves these files and separates per-phase latency and utility. The general instructions below apply to new studies.

For a new paused source only, `python -m benchmarks.reduced plan RUN_ID` checks the seeded schedule, manifest, budgets, scorer, checkpoint hashes, trials and attempts. It creates a separate snapshot in `local/reduced/RUN_ID/source/RUN_ID/` and refuses to replace an existing plan. The source remains resumable independently. The plan follows the first appearance of each uncovered pair in the original seeded schedule. No repetition ID is assigned to a supplementary result.

### Optional physical batches

Leave collection stopped until the cooling issue has been addressed and a new run is explicitly requested. The `collect` action starts real inference and requires an explicit `--limit` of 1 to 16 targets. For example, `& $python -B -u -m benchmarks.reduced collect $run --limit 4` requests at most four targets, then exits. Repeat only when ready for another batch. The limit bounds the batch size and provides no temperature monitoring. There is no automatic restart, retry or handoff to the full study.

To request a stop from another PowerShell window at the repository root, use `.\local\pilot-env\Scripts\python.exe -B -m benchmarks.reduced pause 1798718728109257700`. Wait for the active worker to finish and the batch process to exit. The primary and reduced runners check each other's locks.

Each batch rechecks the plan and saved outcomes, inventory, profiles and model checksums. Every target uses its frozen case, history, budget, exact model and requested device, live admission checks, the original scorer and CUDA telemetry where applicable. A resource blocker before launch leaves the target pending. An execution failure, recorded skip or telemetry issue ends the batch after saving the outcome. Review any failures or warnings before continuing. A stale lock, interrupted target, damaged result or missing digest requires manual inspection. Preserve the files for review.

### Evidence and interpretation

Under `local/reduced/RUN_ID/`, inspect `plan.json`, `results/`, `digests.json` (after the first result) and `coverage.json`. The report recomputes the plan and checks result order, identity, budgets, device and execution metrics. A completed batch automatically refreshes it. The original files, checkpoint, skip recovery and private holdout are outside this output.

- `pending` counts targets without a saved outcome. `unresolved` lists recorded failures and skips. Zero pending alone cannot establish successful coverage.
- `coverage_complete` requires a successful observation for every combination. Check telemetry warnings and read errors separately. `original` and `supplementary` describe their own attempt populations.
- `splits` reports means for quality, strict quality, elapsed seconds and utility on the same fully covered prompts per split. Each prompt has equal weight. Use its first success per candidate, even if later repetitions were faster. A prompt may span different hardware snapshots.
- `repeatability` uses the first two fully successful original groups per prompt. Winner ties follow the stored trial order. These observations describe run-to-run variation and cannot recover the missing repetitions.

## C12.7f response diagnostic

The [paired design](../benchmarks/response_diagnostic.py) derives 20 inputs from training cases. Each runs on both selected Q4 CUDA configurations. Keep the original study files separate. The diagnostic folder under `local/` contains the plan, one numbered JSON file per response, a checksum manifest, thermal samples and a separate manual review. The `answer` field preserves the worker text before scoring. Treat it as untrusted data. Keep all these files local.

For each file, record its SHA-256, a brief reason and one review verdict in `review.json`, keyed by filename. Use `correct` for an unambiguous matching conclusion, `wrong` for a definite different value and `unresolved` for an absent or conflicting conclusion. An intermediate occurrence of the key is insufficient. Record the content independently of the length stop and required answer format. Review labels never enter the frozen scorer or predictor targets.

Replay the completed diagnostic from the project root with its original local artifacts.

```powershell
python -B -m benchmarks.response_report local/c127f-diagnostic-20270102 local/reduced/1798718728109257700
```

The [offline report](../benchmarks/response_report.py) checks the development manifest, plan, response checksums, review bindings, worker limits, execution identity and both grades. It writes `analysis.json` beside the replies. For each matched comparison, both, first only, second only and neither count **pairs**. Compare one factor at a time within a model and problem. Several pairs reuse the same question, so these counts describe the observed examples only.

### Offline final-value validation

Run from the project root with the retained C12.7f files. The [validator](../benchmarks/semantic_replay.py) reads local data only. It verifies the original evidence hashes for the review, response checksum manifest and plan, then replays the frozen trial checks and both grades. No worker or model is needed.

```powershell
python -B -m benchmarks.semantic_replay local/c127f-diagnostic-20270102 local/reduced/1798718728109257700
python -B -m unittest tests.test_semantic
```

The diagnostic directory receives a separate `aqos-final-value-1.json` with per-file verdicts, extracted values, reasons, format flags, a review matrix and breakdowns by task, model and finish reason. The [metric](../benchmarks/semantic.py) uses `correct`, `wrong` or `abstain`. For an abstention, inspect the original numbered JSON. Never convert abstentions to a model failure by default. Bare format checks shape after trimming whitespace, even if the answer is wrong. Unsupported reference types have no format flag.

Precision divides accepted answers confirmed by review by all acceptances. Recall divides the same numerator by all reviewed correct answers, including abstentions. Coverage divides decisions by all responses. The prior review is a development reference. It was visible during rule design.

The controls exclude whole diagnostic families. For each other eligible integer math, integer output or tag training case, they exercise a bare answer, labeled answer, wrong answer, negation, alternative, conflict, intermediate key and length stop. A second set checks negation, appended alternatives and length stops on every retained reply in memory. For each acceptance, changing the last key digit must preserve the extracted value and reverse the verdict. Keep these checks separate from counts of actual model responses.

### Independent final-value validation

The [review protocol](SEMANTIC_REVIEW.md) and [training cases](../data/semantic_validation.json) are frozen separately from the development replay. Run `python -B -m benchmarks.semantic_validation` to check the [lock](../data/semantic_validation_lock.json) and planned pair order without starting a worker.

The [collection verifier](../benchmarks/semantic_collection.py) checks the 48 records against the case order, input text, response checksums, model identities, worker settings and GPU telemetry. It checks temperature samples for all six batches. Run it with the original ignored collection and reduced study directories from the project root.

```powershell
python -B -m benchmarks.semantic_collection local/c127f-independent-20270102 local/reduced/1798718728109257700
```

The command prints aggregate collection metadata without displaying replies or grading them. Keep the coordinator's raw directory private. For review, follow the two-stage blind packet instructions in the frozen protocol. Exclude these inputs and replies from historical benchmark reports and policy training.

## C12.7 completion audit

Run `python -m benchmarks.study --dataset candidate --devices both --expanded --repeats 3` once per independent study. Never start a duplicate while the original process is running. The study appends one record per slot in attempts.jsonl and one per complete case repetition in trials.jsonl. A skip consumes a slot without a generation. Preserve any partial runs separately. Resume is manual and requires a verified checkpoint. Starting a new study creates a different run.

For a manual audit after all groups finish, use the pilot environment from the repository root. Substitute the exact run folder printed at launch.

~~~powershell
$run = "local/studies/1798718728109257700"
& .\local\pilot-env\Scripts\python.exe -B -m benchmarks.expanded_audit $run
~~~

The [audit](../benchmarks/expanded_audit.py) requires a complete frozen manifest, all 420 case repetitions, consistent device identities, the matching 6,720 individual attempts and the original summary. It writes expanded_audit.json in that run directory. Review reasons for omissions, telemetry warnings, termination reasons and changes from strict to extracted quality. Device means describe successful slots only. Retain failed and skipped slots in later policy comparisons. The optional --update-spec flag replaces a single pending marker for the same run. It does not activate a policy or close the checkpoint.

### C12.7b selective recovery

The C12.7e runner starts recovery for run 1798718728109257700 after a successful full audit. The earlier supervisor and watcher have stopped. Leave both stopped. For another completed run, use the pilot Python environment from the project root. Substitute the numeric ID in `python -m benchmarks.retry_skipped RUN_ID`. The optional --update-spec flag requires a matching pending marker.

Require a complete expanded_audit.json and revalidate all 6,720 source records, the frozen set, inventory and calibrations. A nonzero original study exit caused by explicitly recorded skips is expected. A partial, inconsistent or unaudited study blocks recovery. The retry process uses fresh hardware readings and the same worker and scorer. Each slot can launch once. Blocked slots wait in a shared queue with ten-second checks and a ten-minute deferral window starting at the first block. Record remaining blocks and execution failures separately.

The process exclusively creates local/retries/RUN_ID. Inspect plan.json, attempts.jsonl (when slots exist) and coverage.json. An existing directory prevents duplicate passes. Preserve interrupted passes for manual review. Supplemented coverage counts original successes plus successful recovery executions. Do not merge retry timings, validation scores or hardware snapshots into the original paired run.

## C12.3 candidate review

The 30-case pilot is still the default. Use the following commands from the project root for the opt-in [candidate workload](../data/candidate_cases.json). The first command checks eligibility only. The second runs four real development trials.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
& $python -m benchmarks.study --dataset candidate --devices both --plan
& $python -m benchmarks.study --dataset candidate --devices both --variants q8 --cases c123-math-01-b c123-context-01-b --repeats 1
~~~

The draft has 12 two-case groups per task. The two members share a topic, source, operation or lookup target. Dialogue cases include a scripted user turn and acknowledgment. A follow-up can require an earlier turn. Lookup pairs vary passage length and distribute the target across early, middle and late positions. Repeated structure makes these probes useful for controlled comparisons but limits claims about unfamiliar tasks. Difficulty 0 asks the router to infer difficulty.

Only 112 training and 28 validation cases enter the study. The loader filters the 28 reserved cases before case selection, planning, manifest serialization and inference. Even an explicit --cases filter cannot select them. Three repetitions across ten configurations give 4,200 development slots. Keep the original pilot and draft runs separate using dataset, case_hash and schema in inputs.json. Resample by group_id rather than treating paired prompts or repetitions as independent observations.

### C12.3d development freeze

Use the candidate command above. It verifies [c123d-dev-1](../data/development_lock.json) before filtering cases or running smoke tests. The digest covers the ordered 140 records serialized as compact sorted-key JSON with ASCII escapes. This pins group membership, dialogue, references, splits and output limits. The scorer digest uses UTF-8 with LF endings. Candidate manifests record both digests and the freeze version alongside the raw source hash. Keep aqos-pilot-2 unchanged for this comparison. Version and re-review intentional changes.

The 28 public test rows are permanently retired. They remain in the historical source for reproducibility. Never report their scores as generalization evidence. The private holdout belongs outside the development loader and is excluded from Git. Run `python -m benchmarks.holdout_check` on the custodian machine to verify the local file against its aggregate receipt without revealing cases. Public tests use synthetic fixtures and require no private data.

Keep private cases and keys out of prompts for tuning, feature design, logs, training, model selection and reports. Before final scoring, record the policy, model identities, runtime, utility weights, metrics, repetitions and exclusion rules. Use an isolated final evaluator only after that decision. Do not tune on the results or reuse an exposed set for a later policy. The receipt detects drift and does not enforce access control. Restrict local file access and keep a private backup.

### C12.3c review evidence (historical)

For the current draft, run `python -m benchmarks.review_audit` and compare its development and full results with [data/candidate_followup.json](../data/candidate_followup.json). The original ledger below describes commit bf208ba. The current screen flags 139 pairs involving provisional cases and zero between training and validation. Shared operations can still escape this text screen. Review related concepts manually before freeze.

Present each lookup independently with fresh history. Its paired lengths share the same answer to isolate the effect of distractors. Never include the shorter answer in the longer request. Resample by group. The blind solver saw the validation rows before restoration of the checked status field. The final regression suite checks positions, IDs and tags directly. Keep the 28 exposed placeholders out of study runs and replace them all at C12.3d.

#### Historical review at bf208ba

Run `python -m benchmarks.review_audit` from the repository root. Compare the output with the audit and revised SHA-256 in [data/candidate_review.json](../data/candidate_review.json). Hashes use UTF-8 with LF endings. Decisions and paired A/B strict scores refer to the original draft at 2a7477f. Changes record applied edits. The reviewer received prompts, context and history before seeing references and splits.

We accepted equivalent translations and concise summary alternatives. Use the existing maximum over references. ROUGE-L still measures lexical overlap and cannot establish factual accuracy. The SI questions now request full names because normalization folds case. The apple prompt specifies color. Numeric scoring already accepts +61 for math-02-b.

The exact screen compares normalized user instructions and context. The template screen uses same-task SequenceMatcher ratios of at least 0.85 after folding case, replacing digit runs and stripping the standard answer instruction. It excludes context to expose repeated instructions. The revised draft has 333 cross-split matches (144 lookup, 96 code, 72 summary and 21 translation), down from 337. The two pilot matches concern capitals and percentages in training. Similarity counts are screening signals. They can miss shared concepts such as percentage discounts and logical entailment.

At bf208ba the reviewer requested the following actions. Keep all 14 flagged groups provisional. Review math-06 and reasoning-11 alongside pilot examples. Both reserved lookup groups target suffix 61 and all suffix 30 groups are in training. Vary target positions independently of split and ID, then recheck short and long pairs. Group related operations before redistributing or replacing examples, including code-03 where both outputs are 3. Recheck balance and obtain fresh review before freezing. The largest revised admission estimate is 3,117 of 4,096 tokens.

### Independent review before freeze

1. Assign a reviewer other than the author. For each group record group ID, draft hash, reviewer, date, decision, rationale and any corrected references in the review record.
2. Solve both cases without looking at the keys. Check sign, capitalization, output literals, translations, summary fidelity, dialogue dependence and evidence location. Do not execute generated programs.
3. Check near-duplicate templates across splits, including overlap with the original pilot. Move related cases together or replace them. Recheck group balance and verify sufficient context and output budgets.
4. Resolve disagreements before measuring performance. Keep sealed prompts and keys separate from development. The visible reserved cases are provisional. Replace items seen during tuning. Freeze the approved case hashes, split assignments, scorer and budget version and run the independent set only after policy selection.

## C12.1 and C12.2 diagnostics

For the targeted eight-slot check, run the following in the CPU orchestration environment.

~~~powershell
& .\local\pilot-env\Scripts\python.exe -m benchmarks.study --devices both --variants smollm2-360m-q8 --cases math-3 math-5 code-3 code-4 --repeats 1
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

- The default aqos-pilot-2 workload has 30 distinct cases, 23 training and 7 validation, across seven tasks. Cases and candidate order are shuffled with seed 42. One slot is one prompt, repetition, variant and requested device. The paired five-variant run has 900 slots. Infeasible slots are skips. The runner never counts a CPU retry as CUDA.
- Each group stores a common decision snapshot, task hints, context and workload signals. Each attempt gets a fresh admission check. A successful measurement requires matching device, runtime version, file digest, model and variant, plus positive first content time, peak RAM, throughput and content tokens. CUDA also requires positive offload in native logs.
- Total worker latency includes subprocess creation, file verification, loading, generation and measurement. First content time begins before worker verification. Output throughput uses retokenized content. Windows peak working set comes from inside the actual worker. Other platforms use sampled RSS. All memory values use MiB.
- CUDA runs sample NVML before startup and during execution roughly every 25 ms plus query overhead. Record sample count, largest gap and read errors. Device peak includes other processes. Delta from the initial sample can be affected by other workloads. Only worker_vram_peak_mb refers to the worker PID. Where the driver hides this value it remains null. Device estimates remain admission inputs only.
- Predictors use model and format indicators, nominal parameter count, bits, device, workload cues, RAM, CPU load, available VRAM and GPU utilization. Fit on launch snapshots and replay choices with group snapshots. Never use post-generation token counts, observed latency or final memory as inputs. Compare validation error, quality and failure counts alongside utility. The primary score still penalizes host memory only. Measured GPU memory is reported separately.
- Different CPU and CUDA wheel versions confound pure hardware comparisons. Restrict conclusions to the measured runtime combinations. A cold run measures no resident-worker switching. Controlled contention, reviewed final references, independent sealed tests and live optimizer integration remain open.
