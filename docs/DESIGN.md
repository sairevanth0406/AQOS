# AQOS design contract · 1.11

[Architecture and diagrams](../diagrams/README.md) · [Task tracker](../SPEC.md)

## Revision 1.11 - Offline first-choice comparison

The [C15 comparison contract](COMPARISON.md) adds aqos-comparison-1 reports over complete public v2 studies. Training and validation families are disjoint. The prespecified balanced policy is compared with fixed configurations, the heuristic, trees and objective ablations. Clustered intervals are exploratory. Switching sensitivity is separate from measured cold outcomes. No change to the scoring function, admission rules or live policy.

## Revision 1.10 — Candidate workload

Keep the C12.3 draft separate from the default pilot. The study schema stays at aqos-pilot-2 because scoring and limits are unchanged. The manifest records the source dataset and SHA-256 hash. The experimental unit for splitting and uncertainty is the topic or operation group. Each group has two related prompts. Include dialogue history in both preflight and execution. Exclude reserved groups before selecting a diagnostic subset. The separate private holdout is sealed and excluded from development.

## Paired study contract

[Schema and acceptance checks](STUDY.md) for revision 1.9. The v2 pilot separates strict task scores from extracted correctness, raises output budgets and records runtime stop reasons. Treat versions as distinct studies. Keep completion data out of routing features. Run fixed device trials without fallback, independently of chat. Preserve the original CPU experiment. The paired replay shares no live weights or policies with chat. Only pre-decision features may enter the predictor.

## Revision 1.7 — Hardware-aware setup and chat

**Provisioning.** GET /setup scans resources and combines the registry with optional catalog entries. Filter invalid, unavailable and over-budget files. Greedily choose at most three variants, prioritizing unused precisions and families, proximity to 4/8/16 bits, current GPU eligibility, readiness and lower incremental cost. Below four logical CPUs or at 85% CPU load, omit 16-bit suggestions. A model needs a feasible host RAM path even if CUDA is available. A suggestion is not an accuracy ranking.

**Consent and storage.** POST /setup accepts only selected IDs and requires X-AQOS-Action set to install. Recheck combined bytes and each file. Poll GET /setup/job. Setup and generation share one lock in one local server process. Save the selection atomically after successful verification. Failed operations may leave valid downloaded weights for reuse. No automatic deletion.

**Serving.** POST /chat admits only selected, approved variants. The tab sends at most 20 complete exchanges. Drop oldest pairs when the conservative byte bound would exceed every available context. Keep roles intact across model switches. At 85% CPU load the precision target becomes four bits. A compatible active tree can still supply a preference. Otherwise rank by difficulty, baseline tie break and RAM. Never log chat history. The CLI and /generate remain independent CPU controls for research.

**Devices.** For chat, a versioned GPU profile must match the artifact identity and the single detected NVIDIA device. Require utilization below 80% and free VRAM at least file size in whole MiB plus 1,024 MiB working allowance and 512 MiB reserve. Check host RAM again. Confirm positive layer offload from native logs. Allow one CPU retry for a failed GPU launch after cleanup and a fresh RAM check, then continue to the next eligible variant. Profiles represent compatibility checks. Compare CPU and CUDA results separately because runtime versions differ. This policy has no validated latency advantage yet.

## Revision 1.6 — Cross-model routing

C9.5 filters by readiness, context and RAM before sorting. An optional preferred_model groups that model first. Within each group the order is active policy preference, distance from target precision, original Qwen baseline, RAM demand and ID. This deterministic baseline preserves C9 choices at equal precision without claiming optimal quality. Each eligible variant is tried once at most. An exact variant pin is mutually exclusive with model preference.

Use `python -m benchmarks.crosscheck` for isolated synthetic pressure traces, not performance comparisons. Runtime identity checks do not grade responses. Keep the observed SmolLM2 long-context arithmetic failures in the workload review.

## Revision 1.5 — Multi-family runtime

C9.4 uses cpu-template-v2 calibration with the artifact's embedded chat template and model-specific context checks. The model ID is bound to the verified digest by the registry and echoed by the worker. A variant_id pin narrows admission to a single variant and disables substitution. The pilot pins each registered variant separately.

## Revision 1.4 — Multi-model registry

A model ID groups variants that share a family and parameter count. A global variant ID identifies a particular artifact. Keep the original Qwen IDs and digest pins for comparisons. New local manifests supply metadata only. The operator supplies a trusted digest, and the worker checks the bytes. Changes to the model ID, family, size or bits invalidate existing calibration. Reprepare after upgrading and keep older experiment signatures separate.

The registry distinguishes unregistered files, declared variants and approved configurations. C9.2 limits staging to the smaller of unused model budget and free volume space above reserve. C9.3 adds pinned optional repository artifacts via config/catalog.json. Only installed entries join the registry. The current CPU heuristic still ranks by precision and RAM. Cross-family performance comparisons require repeated measurements after runtime validation.

## Revision 1.3 — Execution and fallback

Try each initially eligible ID at most once. Record a numbered attempt as skipped, failed or verified. Before accepting an answer, compare the attempted ID, pinned digest and format with the execution report and require nonempty text. The first choice can differ from the final selection after fallback. These checks establish local consistency, not independent attestation.

Each cold worker has a 180-second default timeout. Stop the launcher and its observed descendants before retrying. Abort retries if cleanup cannot be confirmed. A request with no verified answer returns HTTP 503. The deadline applies per worker, not to the whole HTTP request.

## Revision 1.2 — CPU admission

Profile `cpu-short-long-v1` requires two cold generations per variant. Demand is the largest of registry RAM, whole file MiB plus 256, and 115% of the larger working-set peak rounded up. Reprepare older profiles before serving. Retain separate experiment runs across profile versions.

Sample available host RAM after optional GPU telemetry and again before each attempt. Subtract 512 MiB before applying an experiment cap. Invalid memory readings yield zero capacity. CPU admission is independent of GPU telemetry. Reject GPU requests until a compatible worker and calibrated VRAM profile exist.

## Scope and success

**Decision 1.1 — Option A.** Use frozen pretrained models and their corresponding tokenizers for inference. Freeze the base weights. AQOS learns routing and per-variant performance from its own local experiments. No external router weights, pretrained performance estimators, foundation-model training or fine-tuning are required.

The cold-worker pilot fits independent gradient-boosted regressors for quality, elapsed seconds, peak RAM and a binary failure target. The failure score is an uncalibrated estimate. A target with no observed variation is reported as a constant and cannot demonstrate predictive skill. Skipped candidates supply no training labels. Predictions are evaluated offline only. A separate switching predictor requires resident-worker observations.

For a local request, choose **one feasible prebuilt weight variant before generation**. Optimize measured quality, latency, memory, switching cost and failure risk. Fall back only after a resource change or execution failure. The research question is whether this policy improves held-out utility over simpler choices on the same machine. A negative result is valid. No global optimality or novelty claim is assumed.

Start with one workstation, Qwen2.5-0.5B-Instruct F16, Q8_0 and Q4_K_M GGUF, llama.cpp via Python, and one request at a time. Treat this family as a pilot until the observed quality and timing spread justify a larger study. Leave KV cache behavior entirely to the runtime. Exclude request-time quantization, hosted inference, speculative decoding, pruning and distillation.

## Boundaries

| Owner | Input → output | Invariant |
|---|---|---|
| FastAPI | Prompt, context, output limit, difficulty → response and trace | Preserve /status and /generate. Return 422 for invalid input, 429 when busy, 503 when exhausted. Bind to loopback. |
| Registry | Pinned revision, artifact, digest, runtime → verified row | File presence alone cannot authorize inference. Changed identity invalidates calibration. |
| Analyzer | Validated request → task, token counts, output cap and difficulty | Separate user hint from derived reasoning demand. No raw prompt in live logs. |
| Resource probe | Machine → timestamp, available RAM, CPU load, optional VRAM and GPU load | Missing GPU telemetry is unknown. Do not schedule a GPU job without its budget. |
| Filter | Row, context and snapshot → eligibility and reason | Apply hard limits before scoring. Repeat immediately before allocation. |
| Policy | Eligible rows and features → ranked candidate IDs and predictions | Never relax hard limits. Use the heuristic without a compatible active fit. |
| Executor | Row and request → result, measured identity, resource and timing observations | Bound attempts by candidate count. Never return output with mismatched identity. |
| Evidence store | Attempts and benchmark records → versioned observations | Separate user traces from reviewed reference cases. Keep private data under local/. |
| Offline trainer | Measured train groups → versioned model and manifest | No online self-training. Never promote from fixtures or final test data. |

The initial backend uses a cold worker. A resident worker needs separate capacity accounting and transition benchmarks. Do not infer residency from the previous request. Preserve JSONL export when adding SQLite. A React/TypeScript dashboard can consume the same API after live inference passes. It must identify simulated data and show missing values explicitly.

## Proposed optimizer

Fit original per-candidate feature and scoring code with standard gradient-boosted estimators for quality, execution time, peak memory, incremental switching time and failure probability. Train resource and quality regressors on valid measurements. Train risk on all actual attempts. Distinguish infeasibility from execution errors. For an unobserved transition, fall back to the baseline or collect measurements. Never interpret missing cost as free.

Use the following initial scoring convention. Freeze scale and weight choices on training and validation before opening the test set.

- All losses are clipped to [0,1]. Quality is the reviewed task score. Risk is predicted failure probability.
- Latency excludes incremental switching time. Normalize both by 30 seconds. Count loading only once. For cold workers use total worker time as latency and disable the separate switch term.
- Memory loss is the maximum fraction of usable RAM or applicable VRAM consumed. Start with 512 MiB host reserve. Calibrate additional overhead against observed peaks.
- Initial relative weights for quality, latency, memory, switching and risk are 1, 0.20, 0.10, 0.20 and 1. Multiply the memory weight by 1 plus current memory pressure (fraction of installed memory in use). Subtract all weighted losses from quality. Break ties by lower footprint then stable ID.
- Keep evaluation utility fixed across policies. The initial primary endpoint is the existing C3 score (quality minus 0.20 times clipped total seconds / 30 minus 0.10 times clipped peak host MiB / 2048, failure or infeasible request = -1). Include all retries and routing in total seconds. Report GPU memory separately. Do not compare raw objective scores across machines.

## Experimental protocol and acceptance

1. Validate all three digests and run a deterministic smoke prompt through every variant. Require recorded identity, nonempty answer, measured peak memory, load time, time to first content and throughput. Test corrupt files, changed memory, timeouts, exhausted retries and worker cleanup.
2. Run the 18-case starter set as a pilot only. Estimate runtime and variance before scaling. Target 700 reviewed cases across knowledge, math, code, reasoning, summary, translation and long context. Use deterministic numerical or reference checks, isolated coding tests, ROUGE-L and chrF where appropriate. Never execute generated code on the host.
3. Partition by related prompt families before collection, stratifying tasks and difficulty. Target 60% train, 20% validation and 20% sealed test. Keep repetitions and pressure levels together. Balance output limits and vary difficulty within each task. Reserve an untouched test set for each study.
4. Randomize candidate order with a recorded seed and run at least three repetitions under normal, reduced-budget and measured contention conditions. Label simulated caps separately. Record actual resources, failures and skips. Stop under unsafe pressure. Keep cold and resident results separate.
5. Compare fixed F16, Q8, Q4, resource-only, prompt-only, combined heuristic, existing decision tree and proposed optimizer. Enforce identical safety constraints. Measure first-choice misses separately from final outcomes. Ablate hardware, user difficulty and switching cost.
6. Report per-task quality, mean utility, p50/p95 end-to-end latency, first content time, throughput, peak RAM/VRAM, switch time, routing overhead, refusal and failure rates. Use paired bootstrap intervals over prompt groups. Report successes and failures with denominators.
7. Require higher mean validation utility than the best baseline, no lower mean quality than the heuristic, no increased failure rate versus the heuristic and zero identity or capacity policy violations. Only an explicitly approved, compatible candidate may replace the active version. Keep rollback available. Freeze settings before final evaluation and report negative results.

## Provenance and change control

The original AQOS project design and the December 25 integration notes define the requirements. Prior work includes [PAQ](https://openreview.net/pdf?id=YWn5CbBSKj), [HW-Router](https://arxiv.org/abs/2608.14575) and [ACSeL](https://arxiv.org/abs/2611.07570). Use independently written project code, documented dependencies and attributed model artifacts. No external router source is incorporated.

At each checkpoint update SPEC.md, affected diagrams and tests together. Record any changed interface, feature definition, scoring rule or data split as a design revision. Never silently compare incompatible experiment versions.

## Revision 1.8 — Workload measurement

Keep the existing tree vector stable. Record numeric task cues, explicit brevity, history size and user output instructions at request time. Record model-tokenized message content after generation, excluding role wrappers and BOS. This measurement is a diagnostic only. Feeding it to the pre-request predictor would leak post-selection information. Keep conservative admission until chat-template counts are available before execution.
