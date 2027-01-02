# AQOS implementation tracker

[Design contract](docs/DESIGN.md) · [HLD, LLD and supporting diagrams](diagrams/README.md)

## Repository organization

- [x] Group the runtime, benchmarks, tests, configuration, data, web page and guides by purpose. Update module commands, worker startup, test imports and [navigation](README.md). Preserve the frozen scorer and its default pilot path.
- [x] Reorganized offline suite on host Python with C12.5 tooling (77 passed, two HTTP skips).
- [ ] Verify CPU and CUDA startup in the prepared environments.

## Design revision 1.10

- [x] Option A — Use frozen GGUF weights across model families. Keep Qwen2.5-0.5B-Instruct as the validated Windows baseline. Fit AQOS predictors from locally measured trials, without importing pretrained routers.
- [x] Implement offline per-variant estimation and replay. Verify on fixtures only. Keep promotion separate from fitting.
- [x] Prevent validation and sealed test cases entering training. Reject overlapping group assignments.

- [x] Preserve the C1–C4 prototype as a baseline and verify all four original GitHub checkpoints.
- [x] Define interfaces, optimization objective, prior work, experiment splits, baselines and acceptance criteria.
- [x] Add eight architecture views and automated checks for diagram files, SVG structure and links.
- [ ] Review rendered diagrams when changing a component. Update the affected views with each design decision.

## Implementation and evidence

- [x] Separate model verification from native import and display download progress. Confirm the Windows pilot installed the CPU package but stopped at native import before downloading.
- [x] Native Windows CPU inference passed on this host with Python 3.12.14 and llama-cpp-python 0.3.19. Error 4551 from the previous host did not reproduce.

- [x] C5 — Capture reproducible hardware and runtime diagnostics with aqos/diagnostics.py. CPU is the initial execution target. The first probe found 16,068 MiB installed RAM and no usable NVIDIA telemetry.
- [x] RTX 3050 Laptop 6 GB, driver 580.97. Separate CUDA 12.1 wheel confirmed layer offload on five installed variants. See C9.13.
- [x] C6 — Implement the offline verifier and optional pinned installer. Test digest mismatch, missing files and existing-file protection.
- [x] C6 validation — All three Qwen2.5-0.5B-Instruct files passed local GGUF header and pinned SHA-256 verification on 25 December 2026. F16 = 1,266,425,696 bytes, Q8_0 = 675,710,816 bytes, Q4_K_M = 491,400,032 bytes. Weights remain local.
- [x] C7–C9 preparation — Require smoke approval, invalidate stale approvals, apply provisional RSS headroom, check the artifact digest in the worker and reject mismatched reports. Exercise timeout and identity failures with fixtures.
- [x] Add one-command CPU pilot, per-stage status, deterministic API identity checks and optional offline benchmark replay. Launcher tests use fixtures.
- [x] Windows CPU pilot local/pilots/1798195969644925600/summary.json passed. Reviewed api.jsonl, all three /generate requests returned 200 with matching selected and executed IDs. All 23 tests passed with AQOS_HTTP_TEST=1.
- [x] C7 — Verified all three pinned variants and generated 4 for 2 + 2. Windows worker peak working sets were F16 1095 MiB, Q8 653 MiB and Q4 555 MiB. These short-prompt profiles are provisional. Discard memory and CPU measurements from run 1798195384909230400 because they captured the launcher. Rerun from PowerShell with local/pilot-env/Scripts/python.exe -m benchmarks.pilot.
- [x] C8 — CPU admission uses versioned short and long profiles, fresh RAM checks and a 512 MiB host reserve. Windows run 1798196634817932500 passed all three API checks. F16, Q8 and Q4 peaks were 1133.4, 691.9 and 592.9 MiB. Registry floors of 1900, 1300 and 1000 MiB still govern. All 25 tests passed including simulated pressure and HTTP integration. The CPU baseline is retained separately from C9.13 chat.
- [x] C9 — Windows pilot 1798196879189334400 verified Q4, Q8 and F16 through /generate. A separate forced 0.5 s F16 deadline triggered a fresh RAM check and verified Q8 fallback (4 for 2 + 2). All 31 tests passed with HTTP enabled, including mismatch rejection, timeout cleanup and exhausted attempts.
### Multi-model expansion

Disk capacity determines what can be installed. RAM, device support, context capacity and calibration determine what can execute. Never approve a model based on its filename. Leave runtime KV cache settings unchanged.

- [x] C9.1 — Load a dynamic multi-model registry from config/bank.json and local/registry.d/*.json. Track model ID, family, parameter count in billions and unique variant ID. Reject conflicting metadata, duplicate artifacts and changes to baseline pins. Expose unregistered GGUF files separately through /status and aqos/registry.py.
  - All 34 automated tests passed with HTTP enabled. Synthetic fixtures cover a second model family, shared Q4 precision and a Q5 variant. Windows pilot 1798197769014446800 verified the three original Qwen variants after recalibration. SmolLM2 runtime evidence follows in C9.4.
- [x] C9.2 — Measure available disk space, installed bytes and temporary staging needs. Apply a configurable storage budget. Preserve existing files.
- [x] C9.3 — Verified five GGUFs across two repositories. Optional bartowski/SmolLM2-360M-Instruct-GGUF Q4_K_M and Q8_0 use exact sizes and SHA-256 pins at revision 7be6f65f1db715fe5dc5a4634c0d459b4eed42ec. 39 tests passed. Weights remain local.
- [x] C9.4 — Windows pilot 1798198291464007700 passed all five exact-variant API identity checks across Qwen2.5 and SmolLM2. 41 tests passed. Both SmolLM2 variants returned 2 + 2 = 4 on a short prompt and an incorrect 2 with repeated context. Runtime approval measures execution, not accuracy. Keep these failures for C11 review.
- [x] C9.5 — Windows pilot 1798198427546377100 verified all five identities. Run 1798198505111141000 checked Qwen Q4 baseline, SmolLM2 preference, Qwen to SmolLM2 fallback after a simulated 900 MiB admission cap and a forced timeout, and no launch after simulated exhaustion. Real workers, synthetic pressure. 42 automated tests passed. Measured contention and quality comparisons remain open for C11–C15.

### Hardware recommendations and local chat

- [x] C9.6 — Scan OS, CPU, available RAM, model storage, NVIDIA load and free VRAM on launch and rescan. Treat missing GPU telemetry as CPU only.
- [x] C9.7 — Six catalog choices with GGUF precision, size, RAM estimate, context and pinned source. Qwen2.5-1.5B-Instruct Q4 was untested at C9.7. See C12.4 for local results.
- [x] C9.8 — Suggest up to three compatible variants within the combined disk budget. Favor precision and family diversity and verified device compatibility. This is a heuristic.
- [x] C9.9 — First-run picker supports suggested and individual selections. Browser check confirmed 0 MB for the installed suggestions and 1,118 MB for the uninstalled model.
- [x] C9.10 — A single background installer verifies selected weights, reports progress and runs missing calibration checks. Existing files are preserved. Network download coverage comes from C9.3. The browser check did not download another model.
- [x] C9.11 — Persist successful selections in local/selection.json. Manage models reopens setup. Deselection retains the file and removes it from chat routing.
- [x] C9.12 — Multi-turn chat passes role-tagged browser history to the selected model and excludes content from traces. Loopback HTTP verified two-turn recall using temporary selections.
- [x] C9.13 — Separate Windows CPU 0.3.19 and CUDA 0.3.4 runtimes. Real short and longer CUDA generations passed for each of five installed variants. Live chat used Qwen Q8 on CUDA. VRAM requirements are estimates, not measured peaks. The reference CPU pilot stays separate.

Verification for revision 1.7 covered 49 automated tests, browser selection totals and loopback HTTP with temporary preferences. The 1.5B download was not requested. Conversation history is session-only. Recommendations and routing remain heuristic until the model evaluation stages.

### Research and delivery

#### C12 baseline evidence · aqos-pilot-1

The earlier 900-slot fixture checked software behavior. The following results are from real Windows inference on the RTX 3050 laptop at commit 1be0062. Local run directories are excluded from Git.

- [x] Smoke run 1798293246472589700 completed 10/10 executions with nine reference matches. Qwen Q4 CUDA missed the reference.
- [x] Run 1798293383514049800 covered 30 prompts × 3 repetitions × 5 variants × 2 devices in 49.6 minutes. Of 900 slots, 899 succeeded, none failed and one was skipped. The runner marked the comparison incomplete. Qwen Q8 CUDA skipped validation case context-4, repeat index 2, at 89% GPU load. Preserve the skip and exclude its unmatched CPU result from paired estimates.

| Successful trials | Runs | Mean latency (s) | P95 (s) | First content (s) | Mean tokens/s | Mean peak RAM (MiB) | Mean quality |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU 0.3.19 | 450 | 3.04 | 5.40 | 1.79 | 14.78 | 686 | 0.2425 |
| CUDA 0.3.4 | 449 | 3.27 | 6.09 | 1.98 | 36.11 | 982 | 0.2321 |

Across 449 matched pairs, CUDA generation was faster in all 449 but end-to-end latency was lower in only 91. Mean loading took 1.06 s on CUDA and 0.52 s on CPU. The prompt-level bootstrap interval for CUDA minus CPU latency included zero (approximately −0.05 to +0.45 s). Runtime versions differ. These cold starts with roughly 10.5 output tokens per response cannot establish general device superiority. NVML returned 55,334 samples with zero read errors and 1,587 MiB maximum device usage. Per-worker VRAM was unavailable.

All 150 math and 120 code trials scored zero under strict v1 rules. Separate checks found correct arithmetic embedded in prose, wrong answers and incomplete output. The original logs omit answers and finish reasons, so the relative causes cannot be reconstructed. Do not rescore v1 from guesses.

#### Preliminary C13 replay · same v1 run

Training used 23 prompts and validation used seven, with three repetitions each. The 21 validation decisions are not independent prompts. Higher utility is better.

| Policy | Quality | Utility | Mean seconds |
|---|---:|---:|---:|
| Existing heuristic | 0.1144 | 0.0444 | 3.17 |
| Learned tree | 0.1360 | 0.0964 | 1.92 |
| Offline optimizer | 0.1352 | 0.0942 | 2.33 |
| Fixed SmolLM2 Q8 CPU | 0.2091 | 0.1636 | 2.41 |

The optimizer chose SmolLM2 Q4 CPU 18 times and Qwen Q4 CPU three times. It beat the heuristic but missed the best fixed baseline. No promotion. Mean absolute errors were 0.252 quality points, 0.379 seconds and 17 MiB of peak host RAM. Failure was a constant target with no observed execution failures.

#### C12.1–C12.2 validation · aqos-pilot-2

Run 1798298018296425300 used SmolLM2 Q8 on CPU and CUDA for math-3, math-5, code-3 and code-4, one repetition each. All eight executions stopped normally. Strict matches were 0/8. Extracted matches were 2/8, both math-3. Separate one-token probes reported length stops on both devices. Longer code responses still included wrong values or program text. This diagnostic subset is not a new full pilot or a quality improvement estimate. All 64 automated tests passed with HTTP enabled.

#### C12.3 draft evidence · revision 1.10

| Split | Groups | Prompts | Follow-ups | Long lookups |
|---|---:|---:|---:|---:|
| Training | 56 | 112 | 24 | 8 |
| Validation | 14 | 28 | 6 | 2 |
| Reserved | 14 | 28 | 6 | 2 |

The 140 development prompts fit the 4,096-token conservative admission check. Ten candidates passed preflight for 4,200 planned slots. This was a plan only. Local run 1798298436154210900 executed two training cases (c123-math-01-b and c123-context-01-b) on Qwen Q8 CPU and CUDA. All four stopped normally and matched the references. Both devices counted 22 history tokens on the follow-up and 1,194 content tokens on the lookup. These are integration checks, not a performance estimate. No reserved prompt was sent to a model. Explicit selection of a reserved ID was rejected. All 68 automated tests passed with HTTP enabled.

#### C12.3c independent review (2026-12-26)

A separate AI reviewer answered all 168 draft prompts without references or split labels, then inspected the keys and assignments. The [review record](data/candidate_review.json) covers 84 groups. The reviewer accepted 39, recommended revisions to 31 and flagged 14 for split review.

Against the original keys, all 120 discrete answers earned full credit. So did 23 of 24 translations and eight of 24 summaries. An apostrophe reduced one French score to 0.796. ROUGE-L penalized 16 alternative summaries. These comparisons measure agreement with the original references. They provide no estimate of routing or inference performance.

The revised draft adds 58 alternatives, clarifies wording and reorders one mean problem. The pilot and scoring functions are unchanged. All 69 tests passed with HTTP enabled. The Windows plan still covers 140 development prompts across ten configurations and three repetitions (4,200 slots). No new inference was run.

The [split audit](docs/STUDY.md#c123c-review-evidence-historical) found no repeated inputs or groups crossing splits. Shared templates and predictable lookup positions still limit independence. Keep the 28 visible reserved prompts excluded.

#### C12.3c follow-up (2026-12-30)

The [follow-up audit and review](data/candidate_followup.json) covers 19 revised groups. Lookup IDs now occur at varied positions in shuffled records. Validation uses reordered fields, expression evaluation, contextual translation requests and focused summaries. Code-03 now has distinct outputs. Group membership stays fixed at 112 training, 28 validation and 28 provisional test cases.

| Instruction similarity screen | Previous | Current |
|---|---:|---:|
| Across all splits | 333 | 139 |
| Training vs validation | 153 | 0 |

Training vs validation produced zero matches. All 139 remaining matches involve provisional test items. Zero development matches at 0.85 similarity does not establish semantic independence. Retire all 14 exposed pairs, including the discount and entailment examples, before sealing a new holdout. Screen the replacement against both development and pilot data.

A separate blind AI solver answered 38 cases. All 34 non-summary answers received full credit. Two summaries matched exactly and two faithful paraphrases scored 0.75 and 0.625. No scorer changes. The final lookup checks verify every key and preserve ten long development cases. All 70 tests passed with HTTP enabled. The Windows plan admitted ten configurations for 4,200 slots. No benchmark ran.

#### C12.3d development freeze and private holdout (2026-12-30)

The [development lock](data/development_lock.json) pins the 112 training and 28 validation cases from f1550b9, including keys, order, histories, budgets and split assignments. Candidate runs check the full development digest and aqos-pilot-2 scorer before filtering and store the freeze identity in the manifest. The 30-case pilot remains the default. The 28 public test rows are retired permanently.

A fresh AI author supplied 28 replacement cases in 14 pairs, four per task. The set includes six follow-ups and two long contexts. A separate blind AI reviewer flagged one ambiguous reasoning item. The author revised it and another blind reviewer verified the pair. Final agreement was 22 full scores and six equivalent responses with partial lexical scores (four summaries and two translations). Keep this metric limitation in final reporting. Reviewers found two shared reasoning skills and no repeated problem templates.

The [aggregate receipt](data/holdout_receipt.json) records zero duplicate inputs and zero same-task instruction matches at 0.85 against all 198 public cases. The largest estimated requirement was 2,480 tokens. The combined split is 112/28/28 (66.7/16.7/16.7 percent), retaining the reviewed pairs rather than targeting the approximate 60/20/20 design split. Report uncertainty by group. Four examples per task cannot establish precise task-specific performance.

The holdout is sealed operationally by keeping it outside Git and all development loaders. Local users with filesystem access can still read it. See the [custody procedure](docs/STUDY.md#c123d-development-freeze). Freeze policy and evaluation settings before the final run. No AQOS inference used the new cases. The private verifier passed, 72 automated tests passed with HTTP enabled and the plan confirmed ten configurations for 4,200 development slots. No full experiment was run.

#### C12.4a larger model calibration (2026-12-30)

The first expansion uses the existing pinned qwen25-15b-q4 entry. The Windows installer verified all 1,117,320,736 bytes and the SHA-256 digest against config/catalog.json. Chat selections and the five-variant study defaults are unchanged. The [targeted calibration commands](docs/STUDY.md#c124-targeted-calibration-on-windows) preserve unrelated valid profiles and reject unknown IDs. An existing CUDA profile for another variant cannot satisfy a targeted request.

On the RTX 3050 6 GB laptop, CPU 0.3.19 passed both arithmetic probes with peak working sets of 1,751.4 and 1,815.6 MiB. Retain the 2,400 MiB host floor plus the 512 MiB reserve. CUDA 0.3.4 confirmed offload on both probes. The estimated GPU allowance is 2,089 MiB plus 512 MiB reserve. Keep the application context at 4,096 tokens.

Training-only run 1798628529299181000 used one cold trial per device per case. All four stopped normally and earned full credit. No skips or failures occurred.

| Training case | CPU seconds | CUDA seconds | NVML device peak MiB |
|---|---:|---:|---:|
| c123-math-01-b | 6.73 | 6.70 | 1,602.5 |
| c123-context-01-b | 19.03 | 7.41 | 1,624.3 |

NVML includes other GPU users. These diagnostics establish compatibility only. The expanded preflight admitted six variants across two families and two devices for 140 development cases and three repetitions (5,040 planned slots). The full experiment remains pending. All 74 HTTP-enabled suite tests passed. The private holdout stayed closed.

#### C12.4b expanded inventory (2026-12-30)

The [expanded study](docs/STUDY.md#c124b-expanded-inventory) adds SmolLM2 1.7B Q4_K_M and Q8_0 from [the pinned conversion](https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/tree/1f03464768bfcc0319fc50da8ff5fb20b6417ba2). Both files passed size and SHA-256 checks. They used 2,876,024,768 of 6,529,564,800 available model-budget bytes. This pairs two precisions at a larger size within the second family. Defer Qwen 1.5B Q8 to limit additional memory pressure and Llama 3.2 pending license review. No new family or chat preference was added.

Both variants passed short and longer CPU and CUDA execution checks. Both answered the short CPU arithmetic probe correctly and missed it with repeated context. The largest training worker peaks were 2,692.4 and 2,692.6 MiB. Use 3,100 MiB for each host floor after 15% headroom and rounding, plus 512 MiB reserve. CUDA allowances are 2,030 and 2,760 MiB respectively plus 512 MiB. The NVML peaks below include other applications.

| Training diagnostic | CPU seconds | CUDA seconds | Full matches | Peak GPU used MiB |
|---|---:|---:|---:|---:|
| Q4 math-01-b | 8.68 | 5.91 | 2/2 | 2,309 |
| Q4 context-01-b | 26.87 | 7.07 | 0/2 | 2,341 |
| Q8 math-01-b | 7.51 | 8.27 | 0/2 | 3,039 |
| Q8 context-01-b | 43.68 | 9.51 | 0/2 | 3,078 |

Complete runs 1798629107922822700 (Q4) and 1798629900534802200 (Q8) each used one cold trial per device and case. All eight stopped normally. An initial Q8 calibration hit the RAM guard. After calibration succeeded, run 1798629868110119100 completed only the CUDA lookup (score zero) and skipped three slots for host budget. Retain that incomplete run separately. Do not rank models from two prompts. Measure memory pressure under C12.6.

The final Windows preflight admitted all 16 configurations with 4,384 MiB host budget. Use --dataset candidate --devices both --expanded for C12.7 (140 development prompts x 8 variants x 2 devices x 3 repetitions = 6,720 slots). This is a plan only. Default inventory remains five variants. New predictor inputs encode two families and four parameter sizes separately. All 75 HTTP-enabled suite tests passed. No holdout cases were used.

#### C10 tokenizer validation (2026-12-31)

[Offline validation](docs/EXPERIMENTS.md#tokenizer-validation) used all 140 frozen development cases across eight GGUFs. Both llama-cpp-python builds formatted on the host without GPU offload or generation. Runs 1798717816545133000 (0.3.19) and 1798717843672757000 (0.3.4) produced identical counts per variant and case. All four variants within each family agreed. Content counts differed between families on 73 of 140 cases by up to 206 tokens. No private cases were read.

| Family | Added tokens, single turn (110) | Added tokens, one prior pair (30) | Mean absolute estimate error | Underestimates per 140 | Minimum admission margin | Largest formatted input plus output budget |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 | 29 | 39 | 35.61 | 138 | 94 | 1,333 |
| SmolLM2 | 30 | 41 | 44.94 | 140 | 93 | 1,417 |

The approximate feature underestimated formatted input by up to 336 tokens for Qwen and 420 for SmolLM2. Retain the separate UTF-8 byte admission bound with 96 reserved tokens and 32 per prior message. It covered all 2,240 observations within the 4,096-token context. Longer histories and other templates need separate validation. Keep post-load counts out of pre-request features.

#### C12.5 physical switching results

On 2026-12-31 the Windows RTX 3050 laptop completed four [switching runs](docs/EXPERIMENTS.md#switching), 32 workers and 64 requests with zero skips or failures. Qwen2.5 0.5B Q4/Q8 runs were 1798717694772403700 (CPU) and 1798717724935693000 (CUDA). Larger Q4 cross-family runs were 1798717877493471300 (CPU) and 1798717932920813900 (CUDA). CPU used 0.3.19 and CUDA used 0.3.4. All times below are medians in seconds.

| Device | Destination | Cold | Warm | Release | Switch from other variant in pair |
|---|---|---:|---:|---:|---:|
| CPU | Qwen 0.5B Q4 | 3.061 | 0.119 | 0.152 | 3.177 |
| CPU | Qwen 0.5B Q8 | 3.208 | 0.137 | 0.186 | 3.357 |
| CUDA | Qwen 0.5B Q4 | 3.859 | 0.063 | 0.420 | 4.227 |
| CUDA | Qwen 0.5B Q8 | 4.533 | 0.065 | 0.487 | 5.161 |
| CPU | Qwen 1.5B Q4 | 5.412 | 0.298 | 0.342 | 5.359 |
| CPU | SmolLM2 1.7B Q4 | 6.534 | 0.479 | 0.337 | 7.081 |
| CUDA | Qwen 1.5B Q4 | 4.941 | 0.067 | 0.558 | 5.019 |
| CUDA | SmolLM2 1.7B Q4 | 4.438 | 0.056 | 0.556 | 5.379 |

Each row includes four workers with balanced prompt order. Only two transitions enter each directional median. Each transition sums the preceding release and the destination cold time for that repetition. Cold includes process startup, verification and loading. Warm measures a second independent prompt in that worker. Reuse was faster in these short arithmetic probes. Qwen outputs had one token and SmolLM2 outputs had one or seven. File caching, shared prefixes and output lengths limit extrapolation. No quality comparison, live residency change or policy promotion followed. All 99 tests passed with HTTP enabled.

#### C12.6 physical contention results

On 2026-12-31 the Windows RTX 3050 laptop ran [controlled probes](docs/EXPERIMENTS.md#c126-windows-reproduction) on Qwen2.5 0.5B Q4 and the single pilot training case knowledge-1. Three observations per condition used fresh workers with real competing workloads and unchanged admission checks. No simulated caps or private cases were used. Values are medians. Host CPU represents the whole machine during inference.

| Device and condition | Seconds | First content (s) | Host CPU | Reference matches |
|---|---:|---:|---:|---:|
| CPU baseline | 3.042 | 1.592 | 41.2% | 3/3 |
| CPU with half-core helper | 2.678 | 1.651 | 42.8% | 3/3 |
| CPU with 128 MiB allocation | 2.800 | 1.798 | 45.3% | 3/3 |
| CUDA baseline | 2.892 | 1.610 | 29.5% | 0/3 |
| CUDA with cuBLAS helper | 3.644 | 2.250 | 39.9% | 0/3 |

CPU runs 1798718215109350100 through 1798718255274872800 rotated the three conditions. Free RAM fell by a median 127 MiB before launch under the allocation versus 14 MiB at baseline. CPU first content arrived later under both loads, while elapsed medians were lower. The ranges overlapped. These light probes do not establish a speedup or test memory exhaustion.

The final CUDA series (1798718354784138900 through 1798718404867597800) alternated pair order. Baselines read 0% GPU use before launch. Loaded readings ranged from 38% to 63%. The median elapsed difference was +0.752 s (+26%). Median device peak rose from 984 to 1,107 MiB. NVML recorded 786 samples with zero memory read errors. The helper also increased host CPU use. The small sample cannot isolate a GPU-only effect.

Retain the separate preliminary series 1798718276635531300 through 1798718334385903800. With 10 ms work and 12 ms rest, three of four loaded attempts fell below 20% and were skipped. Three baselines and one loaded run completed. The final series used 25 ms work and 10 ms rest with the same admission bands. Across all 22 attempts, 19 stopped normally, three skipped and none failed execution.

CPU 0.3.19 consistently produced two tokens and matched the reference. CUDA 0.3.4 consistently produced ten tokens and missed strict scoring even at baseline. Answers were not retained. Avoid attributing this difference to load or using these trials to rank devices. Keep them separate from C12.7. All 101 tests passed with HTTP enabled.

#### C12.7 expanded physical benchmark

Windows run `1798718728109257700` launched on 2026-12-31 at 17:35 local time from commit `5c4992e`. Preflight admitted all 16 configurations with 5,924 MiB of host budget. The manifest pins `c123d-dev-1`, `aqos-pilot-2`, seed 42 and the frozen per-task limits. The study uses 112 training and 28 validation prompts, eight variants, CPU and CUDA, and three repetitions. That gives 420 case repetitions and 6,720 requested slots. Keep the private holdout, v1, synthetic fixtures, switching and contention runs separate.

The first 16-slot group matched the attempt log. No final performance estimate is available from the launch check. The original supervisor recorded groups 1 through 195 in `local/c127-20261231/progress.log`. The [C12.7e runner](docs/STUDY.md#c127e-pause-and-resume) handles further collection and the [completion audit](docs/STUDY.md#c127-completion-audit). Review the result before training predictors or marking the checkpoint complete.

##### Power and cooling changes during collection

Run `1798718728109257700` spans multiple power conditions on 2026-12-31. Times below are IST (UTC+05:30). Slot numbers are one-based line positions in the original attempts.jsonl, including skips.

- By 19:19:48, the operator's Control Center screenshot showed Performance mode and both fans at maximum. The first recorded launch after the screenshot was slot 1,795. The actual switch time is unknown. The observed NVIDIA power limit rose from 60 W to 75 W between checks.
- At 19:21:48, after 1,827 recorded slots, Windows saved Best Performance for AC power. Always-on Energy Saver still held the effective mode at Best Power Efficiency.
- At 19:25:31-19:25:35, Always use energy saver was switched off. The automatic 40% battery trigger remained configured. Treat slots 1,882 and 1,883 as transitional. Slot 1,884 was the first launch after that window. At 19:25:55 Windows confirmed Best Performance as both the configured and effective plugged-in mode. The base power plan stayed Balanced.

The original study, supervisor and recovery watcher continued without restart. Keep all records and the frozen scoring rules. Report the mixed power conditions with C12.7 results. For timing sensitivity, distinguish the transition window from later launches and account for workload, model and device mix. The changes were not randomized and cannot establish a causal speedup.

##### Interim matched timings after the power changes

At 19:43 IST on 2026-12-31, the first 2,249 slots of run `1798718728109257700` contained 2,219 successful executions, 30 CUDA eligibility skips and zero execution failures. **Mean elapsed time fell by 20.8% across 234 matched combinations**, with 222 faster in the later window. This snapshot covers 16 distinct prompts.

Compare slots 1–1,881 with 1,884–2,249 in the original attempt log. Exclude the two transitional slots and unsuccessful attempts from timing estimates. Within each window, average successful repetitions for each prompt ID, exact model variant and device. Give each combination present in both windows equal weight. Reductions use the earlier mean as the denominator and unrounded values.

| Elapsed time by device | Matched combinations | Earlier mean (s) | Later mean (s) | Reduction | Faster later |
|---|---:|---:|---:|---:|---:|
| CPU | 122 | 4.201 | 3.433 | 18.3% | 116 |
| CUDA | 112 | 2.906 | 2.185 | 24.8% | 106 |
| Combined | 234 | 3.581 | 2.836 | 20.8% | 222 |

| Matched component | Earlier mean (s) | Later mean (s) | Reduction |
|---|---:|---:|---:|
| Checksum verification | 0.824 | 0.615 | 25.4% |
| Model loading | 0.739 | 0.554 | 25.0% |
| Generation | 1.208 | 1.038 | 14.1% |

Mean output length was 12.58 tokens in both windows. The components exclude other worker overhead. All 234 matches had earlier observations before slot 1,795. None had an earlier observation in slots 1,795–1,881, when Control Center Performance and maximum fans were already confirmed but Windows still reported efficiency mode. The Windows contribution therefore remains unknown. Cooling, GPU power limits, file caching and background load could all affect these timings. Recompute after collection and keep retry measurements separate.

<!-- C12.7 1798718728109257700 -->

#### C12.7b selective recovery

After all 420 groups pass the completion audit, the C12.7e runner starts a separate pass that regenerates only explicit skips from run `1798718728109257700`. It preserves case, repetition, variant, device and budget. The final skip count determines eligibility. Successful and failed attempts are excluded. No retries run alongside the original benchmark.

Keep the original logs and availability penalties intact. [Supplementary measurements](docs/STUDY.md#c127b-selective-recovery) reflect different hardware conditions. Never replace original outcomes in predictor training or policy evaluation. Coverage counts successful executions regardless of answer quality.

<!-- C12.7 1798718728109257700-retry -->

#### C12.7d controlled Windows power-mode experiment

**Planned after the main study and selective retries finish.** Test whether Windows Best Performance reduces elapsed time relative to Best Power Efficiency on AC power. Include Balanced as a third condition. Keep all runs separate from the frozen C12.7 evidence and leave private holdout cases untouched.

1. Preselect a fixed set of short and long training prompts spanning task types. Pin variant IDs, CPU and CUDA runtimes, output limits, seed, worker lifecycle and checksum checks. Use identical workloads in every mode.
2. Keep the base plan, AC supply, Control Center profile, fan speeds and GPU power limit fixed. Disable always-on Energy Saver for all conditions. Record configured and effective modes before each block. Flag overrides and exclude mismatched blocks from paired estimates.
3. Run all six orders of the three modes, one order per block, with consistent warm-up and cooldown rules. Log initial temperatures, clocks, host and GPU load, free memory, power draw and throttling where available. Record missing telemetry. Restore the starting settings afterward.
4. Report paired elapsed-time changes by device with 95% intervals resampled by prompt family. Include first-content latency, loading, verification, generation, output length, quality, skips and failures. Report incomplete pairs and adverse results. Use these results to decide whether power mode warrants a separate predictor experiment.

#### C12.7e verified pause and resume

**First pause on 2026-12-31 at 20:26 IST.** Group 195 of 420 ended with `c123-knowledge-04-a`. Both logs agreed on all 3,120 recorded slots (46.43%). Of these, 3,050 succeeded, 70 skipped CUDA admission and zero failed. The successful executions included 3,002 normal stops, 48 length stops and 66 strict versus extracted score differences. GPU telemetry recorded zero warnings and zero read errors. These are interim counts.

The initial pause occurred between groups with no inference worker active. The runner, supervisor and retry watcher stopped. A byte-verified copy of the manifest and both logs is in `local/checkpoints/1798718728109257700/original/`. The checkpoint records file hashes, the complete seeded schedule digest and the next group. Keep the local study and checkpoint directories together on this laptop.

The first restart continued at group 196 with `c123-context-01-a`, repeat index 1, `q8@cpu`. The second pause saved group 220. A future full continuation would start at group 221 with `c123-summary-05-a`, repeat index 2. Preserve the original skips for C12.7b. [Operating instructions](docs/STUDY.md#c127e-pause-and-resume) include later pause requests and verification.

Record reboot boundaries from `events.jsonl` when analyzing performance. Exclude downtime from throughput and report possible differences in cache state, power, cooling and background load across sessions. A temporary offline continuation with inference disabled passed the 420-group audit and preserved every original byte. All 115 HTTP-enabled suite tests passed. Full completion, the completion audit, selective retries and controlled power measurements remain pending.

#### C12.7f reduced coverage study

**Completed 2027-01-01 at 23:49:48 IST.** Windows run `1798718728109257700` now has one verified success for each of 140 development prompts × eight variants × two requested devices. All 298 additional targets succeeded. The original C12.7 study remains paused at group 220 of 420. Its three-repeat evidence and C12.7b recovery requirements remain separate.

##### Coverage and recovery

The original study resumed at 21:32 IST and paused at 21:58 IST after reported overheating. Its logs agree on 3,520 slots (52.38%), including 3,442 successes, 78 CUDA admission skips and zero failures. There were 55 length stops, 73 strict versus extracted score differences and no GPU telemetry warnings or read errors.

The [reduced audit](docs/STUDY.md#c127f-reduced-coverage-study) selected the earliest success per exact combination in the frozen source. Successful repeats covered some original skips. The 17 unseen prompts required 272 measurements, and previously seen prompts needed 26 additional CUDA measurements. The plan had 90.7% fewer targets than the 3,200 remaining primary slots.

| Development split | Prompts | Source successes selected | Added without CPU cap | Added with CPU cap | Final coverage |
|---|---:|---:|---:|---:|---:|
| Training | 112 | 1,608 | 120 | 64 | 1,792/1,792 |
| Validation | 28 | 334 | 101 | 13 | 448/448 |
| Total | 140 | 1,942 | 221 | 77 | 2,240/2,240 |

The 298 new successes comprised 136 CPU and 162 CUDA measurements. **301 attempts included three interruptions** on `c123-context-04-b`. SmolLM2 1.7B Q8 on CPU hit the thermal stop twice at CPU proxy readings of 92.1°C and 94.1°C. The Q4 CPU attempt stopped when AC power became unavailable. Both targets later succeeded. The audit retained the interrupted attempts and counted each recovered target once. All new successes had known stop reasons (293 normal and five length), five scores changed under extraction, and GPU telemetry had zero warnings or read errors.

After the thermal stops, the controller restricted each worker to one efficiency core (logical CPU 10) and one inference thread, including host work for CUDA. It used batches of eight, CPU/GPU cooldown thresholds of 80/76°C and emergency stops at 90/80°C. The highest readings during restricted collection were 78.1/65°C. The CPU reading came from Windows TZ0, checked against Control Center. The workloads differed across phases, so the temperature change cannot be attributed solely to the restriction.

##### Quality across all 16 configurations

Each prompt receives equal weight within its split. Scores range from 0 to 1 and combine task-specific metrics, including partial credit for summaries and translations. They measure answer quality separately from execution success. The private holdout remained sealed.

| Variant | Training CPU | Training CUDA | Validation CPU | Validation CUDA |
|---|---:|---:|---:|---:|
| Qwen2.5 0.5B F16 | 0.3602 | 0.3513 | 0.2400 | 0.2362 |
| Qwen2.5 0.5B Q8 | 0.3493 | 0.3509 | 0.1290 | 0.1290 |
| Qwen2.5 0.5B Q4 | 0.3326 | 0.2996 | 0.1473 | 0.1177 |
| SmolLM2 360M Q4 | 0.1648 | 0.1616 | 0.1180 | 0.0905 |
| SmolLM2 360M Q8 | 0.1384 | 0.1374 | 0.1164 | 0.0821 |
| **Qwen2.5 1.5B Q4** | **0.6000** | **0.5869** | **0.4504** | **0.4462** |
| SmolLM2 1.7B Q4 | 0.3786 | 0.3524 | 0.2616 | 0.2149 |
| SmolLM2 1.7B Q8 | 0.3106 | 0.3385 | 0.2377 | 0.2404 |

Qwen2.5 1.5B Q4 led both devices. Its CPU and CUDA quality tied on 26 of 28 validation prompts, with one win each. The CPU minus CUDA mean difference was +0.0042. A paired 95% bootstrap interval was −0.0476 to +0.0601 (14 two-prompt families, 10,000 resamples, seed 42). There is no clear quality advantage for either device.

Mean validation quality across configurations was 0.2036 (strict 0.1924), compared with 0.3258 (strict 0.3052) on training. Across all 2,240 observations, 42 reached the length limit. Extraction improved 42 scores, all in math. The scorer awards no extraction credit to truncated answers.

**Routing limits.** Choosing the highest observed quality after seeing each validation answer would yield 0.5978. This is a hindsight upper bound. Nine of 28 prompts scored zero across all configurations, including all four code prompts and three of four context prompts. Only 8/64 code responses hit the length limit. Audit code output formatting and context retrieval on development cases before attributing failures to routing or increasing budgets. Preserve the frozen scores.

##### Timing and routing implications

Compare all candidates only on prompts with all 16 observations from the same collection phase. The original study spanned multiple power modes. The timing comparisons below are descriptive and do not establish a causal device effect. Three validation prompts mixed phases and were excluded from these comparisons.

| Qwen2.5 1.5B Q4, validation | Prompts | CPU mean | CUDA mean | CUDA faster | Mean utility CPU / CUDA |
|---|---:|---:|---:|---:|---:|
| Original study | 19 | 5.036 s | 3.520 s | 18/19 | 0.3239 / 0.3431 |
| Supplement without CPU cap | 6 | 3.552 s | 2.535 s | 6/6 | 0.5892 / 0.6113 |

Mean elapsed time on CUDA was lower by 30.1% and 28.6% respectively. This variant on CUDA had the highest mean utility among the 16 candidates in both subsets. On the 19 original prompts, SmolLM2 360M Q4 on CUDA was fastest at 1.626 s but scored 0.1195 in quality. Keep both as baselines for the latency versus quality trade-off.

Report restricted timings separately. The 39 restricted CPU successes had median latency 8.063 s and mean 21.185 s. The 38 restricted CUDA successes had median 3.241 s and mean 3.156 s. The two recovered CPU targets took 173.68 s and 117.64 s. No validation prompt had all 16 configurations measured under the cap. Exclude these timings and utilities from unrestricted performance fitting.

**Repeatability.** The first two fully successful original groups for each of 65 eligible prompts agreed on both quality measures across all 1,040 matched configurations. The utility winner agreed on 61/65 prompts and the fastest candidate on 35/65. Median absolute relative change in elapsed time was 13.73%. This subset excludes incomplete groups.

**Decision.** Use the reduced evidence for exploratory quality analysis and baseline selection. Keep original admission penalties, measurement conditions and family splits. Do not impute missing repeats, construct shared hardware snapshots across sessions, promote a policy or close C13 final or C15 based on this audit. A separate C13 study must evaluate predictor errors and timing sensitivity under comparable conditions.

#### C12.7f follow-up — offline failure analysis

**Offline review completed on 2027-01-02.** Nine of 28 validation prompts from six families scored zero under both scoring rules on every configuration. All 144 selected executions succeeded. Of these, 130 (90.3%) ended normally and 14 reached the output limit. An additional 91 successful source repetitions on four of the nine prompts also scored zero. They are a consistency check and do not enter the reduced means. No inference ran, no holdout data was opened and no frozen scores changed.

##### Prompt and answer checks

Each row covers eight variants on two devices. The output range uses the worker's retokenized answer counts. The length column counts runtime length stops out of 16. The reference checks used arithmetic, literal field counts and unique ID lookups, without running any prompt text as code.

| Validation prompt | Independent check | Key | Output tokens | Budget | Length stops |
|---|---|---:|---:|---:|---:|
| `c123-code-04-a` | 2 + 4 + 6 + 8 | 20 | 18–128 | 128 | 5 |
| `c123-code-04-b` | 9 + 6 + 3 | 18 | 21–128 | 128 | 2 |
| `c123-code-09-a` | Words in “red green blue” | 3 | 8–128 | 128 | 1 |
| `c123-code-09-b` | Comma-separated fields in `a,,b,`, including both empty fields | 4 | 11–22 | 128 | 0 |
| `c123-context-04-b` | BATCH-41, row 48 of 62 | 85048 | 2–48 | 48 | 1 |
| `c123-context-09-a` | ASSET-17, row 3 of 3 | 69546 | 2–19 | 48 | 0 |
| `c123-context-09-b` | ASSET-17, row 16 of 62 | 69546 | 2–48 | 48 | 3 |
| `c123-math-09-a` | 3 × 60 + 17 minutes | 197 | 2–96 | 96 | 2 |
| `c123-reasoning-04-b` | Sixth term, 5 + 5 × 4 | 25 | 2–22 | 64 | 0 |

**Code.** All 64 validation responses used at least eight tokens for one- or two-digit keys. The ten credited training responses out of 256 used one or two tokens. Training asks for printed output and validation asks for an expression value. The mismatch warrants a format check. Counts alone cannot distinguish an explanation containing a correct value from an incorrect calculation. Increasing the budget would leave the 56 normal stops unexplained.

**Context.** Training rows put the ID first and explicitly label the tag. Validation rows put the five digits first, use slashes and give the field order in the question. Training earned credit on 60/128 short and 37/128 long lookups. Validation earned 1/32 short and 0/32 long. The three-row ASSET-17 prompt failed even with 16 normal stops. The largest input among the nine prompts was 1,037 message-content tokens before chat formatting, with a configured 4,096-token window. Test layout, target position and length separately. Current splits confound them.

**History and task features.** All 48 measurements on the three history-dependent prompts recorded 20–22 history tokens. The worker received history. Whether the models used it correctly is unknown. The [task heuristic](aqos/core.py) examines the current prompt and labels the two follow-up code questions, the time conversion and the sequence question as `general`. The [study](benchmarks/study.py) uses the frozen task for grading and runs every eligible configuration. This feature mismatch matters for C13, but did not select the wrong grader.

##### Scorer checks and next decision

All nine keys earned full strict credit. Synthetic checks against the [frozen scorer](benchmarks/evaluation.py) accepted `Output: 20` on a normal code stop but rejected `Answer: 20` and `20.`. Math accepted `Answer: 197` but rejected `197 minutes`. Context rejected `Tag: 69546` and reasoning rejected `Answer: 25`. Wrong values and ambiguous alternatives received zero. These examples establish sensitivity to formatting. The study removes the answer text after grading, so the historical false-negative rate cannot be measured.

**Offline decision.** Retain the scorer, keys, budgets, inventory and original measurements. Use a separate training-only diagnostic to compare output format, history and tag layout while preserving the raw replies for review.

The local audit in `local/reduced/1798718728109257700/offline_followup.py` verifies the existing analysis and writes `offline_followup.json` with per-prompt counts and synthetic scorer checks. It blocks worker execution and preserves the original report.

#### C12.7f diagnostic inference

**Completed on 2027-01-02.** The [diagnostic design](benchmarks/response_diagnostic.py) produced 20 training-only inputs from five underlying problems. Each ran once on Qwen2.5 1.5B Q4 and SmolLM2 1.7B Q4 on CUDA. Seed 42 shuffled the inputs and model order within each pair. No validation prompts or private holdout cases ran. These 40 replies are separate from the 2,240 reduced observations.

**Worker and thermal checks.** Each worker used logical efficiency core 10 with one generation thread and one batch thread. The controller ran five batches of eight with at least 60 seconds between batches and ten stable seconds at or below 75°C CPU and 66°C GPU before restarting. It monitored the Windows TZ0 CPU proxy and NVIDIA GPU with cooldown thresholds of 80/76°C and emergency stops of 90/80°C. Across 1,508 samples in 9 minutes 2 seconds, the peaks were **75.1°C CPU proxy and 72°C GPU**. The longest gap was 0.707 seconds. There were no threshold events, skips, interruptions, NVML warnings or read errors. Keep all timings separate from unrestricted runs.

**How to read the results.** Strict and credited counts use the frozen rules. The separate content review checks whether the reply clearly gives the expected final value, even with extra text. A conflicting or unfinished conclusion stays unresolved. A length stop can occur after a clear conclusion, so length overlaps the other columns. No generated code ran. One AI reviewer examined these training examples with the keys visible.

| Task | Replies | Strict | Credited | Correct value | Wrong value | Unresolved | Length stops |
|---|---:|---:|---:|---:|---:|---:|---:|
| Code | 16 | 0 | 0 | 8 | 6 | 2 | 3 |
| Context | 16 | 6 | 6 | 14 | 2 | 0 | 0 |
| Math | 4 | 2 | 2 | 2 | 2 | 0 | 0 |
| Reasoning | 4 | 2 | 2 | 2 | 2 | 0 | 0 |
| **Total** | **40** | **10** | **10** | **26** | **12** | **2** | **3** |

**Format and stopping.** Both scoring rules credited 10/40 (25%). Of the 30 zeroes, 16 gave a clear correct value with unrequested text, eight each in code and context. Fifteen of those 16 ended normally. Across all replies, 26/40 (65%) gave the correct value by review. This measures the final value alone. Extra prose violates the requested format and explanations can contain errors. Qwen earned credit on 10/20 and gave the right value on 15/20. SmolLM2 earned credit on 0/20 but gave the right value on 11/20.

**Code.** The arithmetic expression `2+3*4` yielded the right value in 7/8 replies. The unique-letter count for `cocoa` yielded it in 1/8, with an incorrect explanation even in that reply. Six gave the wrong count. Neither removing `print` nor moving the snippet into history changed the total correct values (4/8 on each side of each comparison). Each comparison had one pair favoring either side. All three length stops were direct Qwen code replies at the 128-token budget. One already concluded 14. One showed an equation ending in 14 before the conclusion cut off, and one listed the unique letters without giving the count. The latter two remain unresolved. Counting the completed equation would raise the reviewed total to 27/40 without changing either frozen grade.

**Context.** The same PARCEL-17 lookup ran with three or 62 rows, the target in row one or three, and labeled fields in ID-first or tag-first order. Both lengths gave the correct tag in 7/8 replies, with exactly the same successes across lengths. Both errors occurred on SmolLM2 with tag first and the target in row three. It returned a different parcel's tag once and the ID suffix once. This single lookup cannot isolate an independent layout or position effect, or explain the different slash-delimited validation tables.

**History.** Qwen answered both the percentage and end-time questions correctly in both turn arrangements. SmolLM2 missed both in each arrangement. Moving the premise into a prior turn showed no consistent advantage here. The small set of repeated problems cannot establish a general history effect or a model ranking.

**Evidence and decision.** The [offline replay](docs/STUDY.md#c127f-response-diagnostic) verified all 40 raw records and reproduced both grades. The local folder `local/c127f-diagnostic-20270102/` retains the plan, per-trial JSON under `responses/`, checksums, temperature trace, `review.json`, `responses.md` and `analysis.json`. Keep the frozen scorer, budgets, policy and historical results unchanged. The original 144 validation replies were discarded, so their error mix remains unknown. Before revising scoring, test a separate content metric against more training problems, including wrong values and ambiguous conclusions. Preserve exact-format compliance as a separate measure. C12.7 and C13 final remain open.

#### C12.7f semantic correctness metric

**Offline development replay on 2027-01-02.** The [first version](benchmarks/semantic.py), `aqos-final-value-1`, checks whether a reply states the expected final value. It handles decimal math, integer program outputs, five-digit tags and 24-hour HH:MM answers. It does not judge the explanation, execute code or score open-ended text. The replay used the 40 retained replies from five training problems. No inference ran and the private holdout stayed closed.

**Scoring rule.** On a normal stop, extract one bare value or one recognized assertion from the entire reply. Check any stated lookup ID or quoted expression against the question. Compare math by decimal value and other outputs literally, preserving leading zeroes. A different value earns a wrong verdict. Unsupported replies, conflicting answers and all length stops go to review. The parser sees no review labels or model identity. A separate format flag checks whether the reply contains only the requested value type, regardless of correctness.

| Task | Replies | Frozen credit | Bare format | Accepted | Wrong | Sent to review |
|---|---:|---:|---:|---:|---:|---:|
| Code | 16 | 0 | 0 | 5 | 3 | 8 |
| Context | 16 | 6 | 6 | 13 | 2 | 1 |
| Math | 4 | 2 | 4 | 2 | 2 | 0 |
| Reasoning | 4 | 2 | 3 | 2 | 2 | 0 |
| **Total** | **40** | **10** | **13** | **22** | **9** | **9** |

The metric retained all ten frozen matches and recognized 12 additional correct values, five in code and seven in context. Three bare answers were wrong. The change from 10 to 22 describes the scoring rule on identical replies. Model performance did not change.

| Prior AI review | Accepted | Wrong | Sent to review |
|---|---:|---:|---:|
| Correct value | 22 | 0 | 4 |
| Wrong value | 0 | 9 | 3 |
| Unresolved | 0 | 0 | 2 |

**Agreement and limits.** The metric decided 31/40 replies (77.5% coverage). All 22 accepted answers matched the prior review (100% observed precision), covering 22/26 reviewed correct values (84.6% recall). It abstained on all three length stops and six other replies. Four missed correct values came from one length stop, two multi-sentence answers and one full table row. Eight of nine abstentions were code replies. The same replies informed rule design and a single AI reviewer supplied the labels. These figures measure development agreement only.

**Additional offline checks.** The [validation replay](docs/STUDY.md#offline-final-value-validation) passed 288 constructed checks on 36 prompts in 18 other training families and 142 checks derived from the retained replies. These test parser behavior under wrong values, negation, alternatives, truncation and changed keys. They add no model observations.

**Decision.** Keep this metric diagnostic. Preserve `aqos-pilot-2`, all historical grades, budgets, predictor targets and routing. Leave abstentions explicit. Before adoption, freeze the rules and compare against independently reviewed replies from new training families, especially multi-sentence code answers and conflicting conclusions. Report false acceptances, missed correct answers and coverage separately. The original validation texts remain unavailable.

#### C12.7f independent semantic validation

**Steps 1–3 prepared offline on 2027-01-02.** The earlier 40 replies remain development evidence only. Step 4 uses a separate collection. Step 5 records the blind review. The adoption decision remains open.

**1. Freeze the metric.** The [validation lock](data/semantic_validation_lock.json) pins `aqos-final-value-1` from commit `bd8ce41`, the original `aqos-pilot-2` scorer, the development bank digest, the new cases and keys, the review protocol, the plan checker and the ordered schedule. Run `python -B -m benchmarks.semantic_validation` before collection and before analysis. The [read-only check](benchmarks/semantic_validation.py) fails on drift. Preserve both scores and abstentions separately. Do not tune this version on the new replies.

**2. Prepare fresh inputs.** The [supplemental training bank](data/semantic_validation.json) contains 24 distinct problems. Each task has three direct questions and three with conversation history. In each arrangement, two request a bare answer and one requests a brief explanation plus a final value. Report these styles separately because the bare-format flag cannot measure compliance with an explanation request.

| Task | Example operations | Prompts | Token limit | Planned replies |
|---|---|---:|---:|---:|
| Integer code output | Base conversion, sorting, tie rounding, substring position | 6 | 128 | 12 |
| Math | Median, area, fractions, determinant, probability, common divisor | 6 | 96 | 12 |
| Time reasoning | UTC offset, departure selection, clock correction, shared availability | 6 | 64 | 12 |
| Tag lookup | Active row, revision, alias, range, matrix cell, capacity threshold | 6 | 48 | 12 |
| **Total** | | **24** | | **48** |

The locked schedule pairs Qwen2.5 1.5B Q4 CUDA with SmolLM2 1.7B Q4 CUDA on each input. Each model goes first in 12 pairs. The cases remain outside the original benchmark, predictor data and sealed holdout.

**3. Establish independent review.** The [blind review protocol](docs/SEMANTIC_REVIEW.md) requires two reviewers independent of the authors and each other. They solve each problem before seeing its reply, then record the asserted final value or an unresolved conclusion. Hide the reference keys, model identity, finish reason and grades. Judge format and explanation quality separately. Preserve disagreements for blind adjudication and seal labels before comparison. Report false acceptances, missed correct answers, abstentions, precision, recall and coverage with denominators.

**Offline checks and limits.** The [tests](tests/test_semantic_validation.py) cross-checked all keys without executing prompt text, checked pair and batch balance and exercised drift detection. The normalized inputs had no exact duplicates in the pilot or public development bank. The metric author prepared the cases. The preparation checks alone cannot establish generalization. Step 5 independently checks the keys and compares judgments with the frozen rules.

##### Step 4 guarded collection

**Completed 2027-01-02.** All 48 scheduled CUDA executions produced verified raw replies in the frozen order, 24 per model and 12 per task. Each of the six batches contained four complete pairs. There were no skips, deferrals, failed attempts, interruptions or retries. The collection took 11 minutes 7 seconds including preflight and five scheduled cooldowns.

| Requested style | Replies | Normal stops | Length stops |
|---|---:|---:|---:|
| Bare value | 32 | 27 | 5 |
| Brief explanation and final value | 16 | 10 | 6 |
| **Total** | **48** | **37** | **11** |

The 11 length stops comprised five math, four time reasoning and two code replies. All context replies stopped normally. Retain every length stop for blind review. The finish reason alone cannot establish whether the reply gave a complete answer.

**Worker and temperature checks.** All 48 workers ran on logical efficiency core 10 with one generation thread and one batch thread. Windows TZ0, the CPU temperature proxy, peaked at **69.1°C** and the NVIDIA GPU peaked at **68°C**. The guard recorded 1,858 samples with a maximum gap of 0.688 seconds. Each launch had matching batch telemetry. The five breaks between the previous save and the next launch lasted 64–65 seconds. Neither the 80/76°C cooldown thresholds nor the 90/80°C emergency thresholds were reached. NVML recorded at least 116 samples per worker with no warnings or read errors.

**Evidence.** The [offline verifier](benchmarks/semantic_collection.py) checked all 48 files against the schedule, exact inputs, model digests, runtime, CPU restrictions and telemetry. The ignored folder `local/c127f-independent-20270102/` contains `responses/00.json` through `responses/47.json`, the plan, controller, logs, temperature trace, collection report and checksums. SHA-256 of `digests.json` is `662e99dd4bd72cf43b8b82c61463b3f01d457f4aa34438b3aa299a3bcca320e6`.

**Review boundary.** Collection ended with 48 ungraded replies. The coordinator kept the raw files separate from the blind packets.

##### Step 5 independent blind comparison

**Completed offline on 2027-01-02.** Two independent AI reviewers solved the 24 problems before seeing the 48 anonymized replies in separately shuffled packets. Both matched every reference key. The coordinator sealed the solutions before releasing replies and sealed judgments before scoring. No new model responses were generated.

Both reviewers agreed on the asserted value, resolution status and requested format for 48/48 replies. No scoring dispute required adjudication. They agreed on explanation issues for 41/48. For seven unfinished explanations, both agreed the conclusion was unresolved but differed on whether to flag the explanation. The [full results](docs/SEMANTIC_RESULTS.md) preserve the disagreements and give task, model, style, history, finish and paired comparisons.

| Blind review | Metric accepted | Metric rejected | Metric abstained | Total |
|---|---:|---:|---:|---:|
| Correct | 5 | 0 | 12 | 17 |
| Wrong | 0 | 9 | 14 | 23 |
| Unresolved | 0 | 0 | 8 | 8 |
| Total | 5 | 9 | 34 | 48 |

**Coverage is the main limitation.** Both original scoring rules credited 2/48. The final-value metric retained both and accepted three more correct code replies. It decided 14/48 (29.2%), with 5/5 observed precision and 5/17 recall (29.4%). It made no false acceptances or false rejections, but abstained on 12 correct replies. Ten of those ended normally. It abstained on all 16 explanation requests and all 11 length stops. These sets overlap. Only five acceptances support the precision estimate.

**Step 6 remains open.** Use the [decision inputs](docs/SEMANTIC_RESULTS.md#step-6-decision-inputs) to assess whether to retain, revise or adopt this metric. The frozen rules, original benchmark grades, predictor targets, routing and private holdout remain unchanged. The aggregate results support the decision from a clean checkout. Replaying the [offline comparison](benchmarks/semantic_comparison.py) requires the private local evidence.

#### Revised checkpoints

- [x] C10 engineering — Collect workload signals and model-specific content counts. Real counts were recorded in v1.
- [x] C10 validation — Compare tokenizers and quantify template overhead before routing.
- [x] C11 pilot — 30 cases across seven tasks with disjoint training and validation groups.
- [x] C11 final — Review references and freeze an untouched test split alongside C12.3.
- [x] C12 engineering — [Paired study](docs/STUDY.md) with fixed device identities, skips and sampled VRAM.
- [x] C12.1 — Preserve strict scores and separately recognize explicit numeric conclusions and literal output wrappers. No generated program execution. Version quality labels as aqos-pilot-2.
- [x] C12.2 — Increase per-task output budgets, log finish reasons and distinguish limit stops, normal stops and unknowns. The chat defaults remain unchanged.
- [x] C12.3a — Draft [168 candidate prompts](data/candidate_cases.json) in 84 related pairs across seven tasks, separate from the 30-case pilot. Each task has 16 training, four validation and four reserved prompts.
- [x] C12.3b — Check duplicates, group isolation, history roles, math and code keys, tag lookups and context capacity. Verify the [candidate study path](docs/STUDY.md) without launching a full benchmark.
- [x] C12.3c — Independently review all references, wording, shared templates and split assignments. Resolve ambiguous answers, translation alternatives and summary scoring. Record reviewer decisions before freezing a new version.
- [x] C12.3c follow-up — Rebalance lookup targets, separate related template families and re-review changed groups. C12.3d supersedes the exposed groups.
- [x] C12.3d — Freeze 140 development cases and verify a separate 28-case private holdout. Reserve final scoring for C15.
- [x] C12.4a - Verify Qwen2.5 1.5B Q4 on CPU and CUDA and preflight the six-variant study.
- [x] C12.4b - Evaluate additional larger families or precisions against available RAM, storage and permissions. Record exclusions and finalize the study inventory.
- [x] C12.5 tooling - Two requests per worker, directional transitions and separate release timing. Physical results above. See [experiment instructions](docs/EXPERIMENTS.md).
- [x] C12.5 — Measure resident workers, cold starts and switching costs separately.
- [x] C12.6 tooling - Bounded CPU and RAM probes and externally supplied GPU load with measured admission bands. Physical runs recorded above.
- [x] C12.6 — Run controlled CPU, RAM and GPU contention experiments, separating simulated caps from measured load.
- [x] C12.7 launch - Start the full 6,720-slot physical study and verify the first complete group.
- [ ] C12.7 — Repeat the expanded paired study under a frozen metric and budget version. Audit omissions, stop reasons and disagreement between strict and extracted scores. Keep v1 separate.
- [x] C12.7b tooling - Verify full source and retry only explicitly skipped slots in an isolated pass.
- [ ] C12.7b results - Review the recovery audit and unresolved slots after C12.7 finishes.
- [ ] C12.7c - Compare original and supplementary coverage and assess sensitivity to missing outcomes.
- [ ] C12.7d - [Compare effective Windows power modes](#c127d-controlled-windows-power-mode-experiment) under fixed cooling and hardware conditions after recovery.
- [x] C12.7e - [Verify shutdown-safe pause and resume](#c127e-verified-pause-and-resume) at complete 16-slot boundaries and preserve the recovery plan.
- [x] C12.7f tooling - [Freeze the reduced plan](#c127f-reduced-coverage-study), audit existing coverage and support bounded collection and separate evaluation.
- [x] C12.7f collection - Verified 298/298 supplementary successes and 2,240/2,240 development combinations, including both recovered targets.
- [x] C12.7f review - Reconciled three interruptions, audited telemetry and separated single-core timings from the other phases.
- [x] C12.7f follow-up (offline) - Check all nine zero-score validation prompts, keys, token counts, history and scorer behavior. Preserve the frozen evidence.
- [x] C12.7f follow-up (diagnostic inference) - [Review all 40 training-only replies](#c127f-diagnostic-inference), separate format errors from incorrect or unresolved values and verify thermal and worker limits.
- [x] C12.7f semantic correctness (offline) - [Replay the first final-value metric](#c127f-semantic-correctness-metric) on 40 retained replies and verify format, abstentions and synthetic controls.
- [x] C12.7f independent validation 1 - [Freeze the metric and offline plan](#c127f-independent-semantic-validation) before collection.
- [x] C12.7f independent validation 2 - Prepare 24 supplemental training prompts and check their reference keys.
- [x] C12.7f independent validation 3 - Define blind review, adjudication and reporting criteria.
- [x] C12.7f independent validation 4 - [Verify 48 fresh replies](#step-4-guarded-collection) from six guarded batches of eight, separate from the benchmark.
- [x] C12.7f independent validation 5 - [Compare the locked metric with sealed blind judgments](#step-5-independent-blind-comparison) on all 48 replies.
- [ ] C12.7f independent validation 6 - Review errors, coverage and limitations before deciding whether to retain, revise or adopt the metric.
- [x] C13 engineering — Offline model and device predictors and preliminary v1 replay.
- [x] C13 persistence - Versioned local JSON trees, export parity on 900 fixture observations, validation eligibility and file integrity checks. No real policy approved.
- [ ] C13 final — Retrain and validate on reviewed data. Assess failure prediction only if failure examples exist.
- [x] Offline regression after C14 framework - 84 passed, 2 HTTP skips on host Python. The optional HTTP run stalled and was stopped. Real hardware experiments and live verification remain open.
- [x] C14 offline framework - Compare three adaptive profiles against the original replay. Use a separate fixed-resident sensitivity report. See [experiments](docs/EXPERIMENTS.md).
- [x] C14 chat integration - Opt-in first choice and device, profile checks and fallback. [Activation and rollback](docs/EXPERIMENTS.md#adaptive-chat). 91 offline tests passed, two HTTP skips. No policy enabled.
- [ ] C14 real validation - Verify live optimization, fallback and rollback on target hardware.
- [x] C15 engineering - [Paired comparison tool](docs/COMPARISON.md), baseline and ablation replay, failure accounting, group bootstrap and optional switching sensitivity. A simulated expanded run exercised 6,720 slots, 29 policies and 14 validation families. No measured performance claim.
- [ ] C15 evidence - Run on real expanded v2 trials. Review regressions, missing measurements and uncertainty. Measure retry behavior, overhead, refusals and switching separately.
- [ ] C15 final - Freeze the chosen settings before independent holdout scoring. Keep private cases out of validation.
- [ ] C16 — Add local SQLite observations and an interactive dashboard. Verify live HTTP.
- [ ] C17 — Reproduce on the target machine and publish the final report and setup instructions.

Scope follows AQOS Project Concept & System Design, sections 5–13. Choose a feasible model family, size and prebuilt precision for each request from the installed inventory. Leave runtime cache defaults untouched. No KV cache strategies, controls, training features or experiments.

## C1 · Scope and reproducibility
- [x] Create independent Major_Project repository and define checkpoints.
- [x] Keep local weights, prompts, results and generated models out of version control.

## C2 · Local inference
- [x] Record CPU, RAM and available NVIDIA telemetry.
- [x] Validate a local configuration bank and implement inference with performance measurements.
- [x] Analyze prompt, context, output budget and difficulty. Filter by resources and retry feasible alternatives.

## C3 · Learning and experiments
- [x] Supply six task families with references, repeated trials and constrained memory tests.
- [x] Log trials and compute quality minus weighted normalized latency and memory.
- [x] Fit a decision tree on offline labels, compare held-out prompt groups with static and heuristic policies and ablations, gate model promotion.

## C4 · Application and verification
- [x] Expose local UI and HTTP endpoints. Record request outcomes without storing raw prompts.
- [x] Run automated tests including failure and fallback paths. Document reproduction and retraining.
- [x] Exercise the routing and evaluation pipeline with fixtures. Seven checks passed including 144 simulated trials, API handlers, worker IPC, memory changes and fallback. No measured LLM results yet.
- [x] HTTP tests, browser setup controls and live two-turn local API chat verified. Dashboard validation remains in C16.

## Remaining validation and delivery
- [ ] Validate production-size variants on target hardware and run repeated full benchmarks with reviewed references.
- [ ] Review held-out results before deploying a learned selector.
- [x] Publish C1, C2 and C3 to sairevanth0406/AQOS on main and verify the commits.
- [x] The original pilot host reported WinError 4551. See C7 for the successful run on the current Windows host.
- [x] Synchronize local tracked source from verified GitHub cd06577 without replacing local environments or weights.
- [ ] Reconcile local Git history with GitHub when direct Git access is available. Browser uploads create separate commit IDs.

## Delivery

C4 includes the application, tests, preflight and README. Check the [main branch history](https://github.com/sairevanth0406/AQOS/commits/main/) for published checkpoint versions.

Update this file when each task passes. Preserve failed runs in the local experiment logs. Pruning, distillation and distributed serving are optional extensions outside this MVP.
