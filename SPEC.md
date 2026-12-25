# AQOS implementation tracker

[Design contract](DESIGN.md) · [HLD, LLD and supporting diagrams](diagrams/README.md)

## Design freeze 1.1

- [x] Option A — Use frozen Qwen weights for generation. Fit AQOS predictors from locally measured trials, without importing pretrained routers.
- [x] Implement offline per-variant estimation and replay. Verify on fixtures only. Keep promotion separate from fitting.
- [x] Prevent validation and sealed test cases entering training. Reject overlapping group assignments.

- [x] Preserve the C1–C4 prototype as a baseline and verify all four original GitHub checkpoints.
- [x] Define interfaces, optimization objective, prior work, experiment splits, baselines and acceptance criteria.
- [x] Add eight architecture views and automated checks for diagram files, SVG structure and links.
- [ ] Review rendered diagrams when changing a component. Update the affected views with each design decision.

## Implementation and evidence

- [x] Separate model verification from native import and display download progress. Confirm the Windows pilot installed the CPU package but stopped at native import before downloading.
- [ ] Resolve Windows Application Control error 4551 with an approved runtime. Recheck import, artifacts and API execution separately. No model inference has passed on this machine yet.

- [x] C5 — Capture reproducible hardware and runtime diagnostics with diagnostics.py. CPU is the initial execution target. The first probe found 16,068 MiB installed RAM and no usable NVIDIA telemetry.
- [ ] Confirm optional GPU hardware, drivers and supported offload before enabling GPU scheduling.
- [x] C6 — Implement the offline verifier and optional pinned installer. Test digest mismatch, missing files and existing-file protection.
- [x] C6 validation — All three Qwen2.5-0.5B-Instruct files passed local GGUF header and pinned SHA-256 verification on 25 December 2026. F16 = 1,266,425,696 bytes, Q8_0 = 675,710,816 bytes, Q4_K_M = 491,400,032 bytes. Weights remain local.
- [x] C7–C9 preparation — Require smoke approval, invalidate stale approvals, apply provisional RSS headroom, check the artifact digest in the worker and reject mismatched reports. Exercise timeout and identity failures with fixtures.
- [x] Add one-command CPU pilot, per-stage status, deterministic API identity checks and optional offline benchmark replay. Launcher tests use fixtures.
- [ ] Confirm a successful real pilot in local/pilots/RUN_ID/summary.json and review api.jsonl before benchmarking.
- [ ] C7 — Smoke-test all three real variants. Record calibrated resource profiles.
- [ ] C8 — Implement calibrated RAM and optional device-aware feasibility with fresh resource checks.
- [ ] C9 — Verify selected and executed identities, failures, timeouts and bounded fallback.
- [ ] C10 — Add tokenizer-based context measurement and richer workload features.
- [ ] C11 — Review task references and metrics. Freeze grouped train, validation and test partitions.
- [ ] C12 — Collect repeated real observations including controlled resource pressure and switching.
- [ ] C13 — Train and validate per-configuration performance predictors.
- [ ] C14 — Integrate the adaptive optimizer, baseline fallback and rollback.
- [ ] C15 — Evaluate baselines and ablations. Report uncertainty and negative results.
- [ ] C16 — Add local SQLite observations and an interactive dashboard. Verify live HTTP.
- [ ] C17 — Reproduce on the target machine and publish the final report and setup instructions.

Scope follows AQOS Project Concept & System Design, sections 5–13. Choose a prebuilt weight variant for each request. Leave runtime cache defaults untouched. No KV cache strategies, controls, training features or experiments.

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
- [ ] Run the optional HTTP integration test and verify the UI with a live server. Windows socket-pair creation stalled in the restricted environment.

## Remaining validation and delivery
- [ ] Validate production-size variants on target hardware and run repeated full benchmarks with reviewed references.
- [ ] Review held-out results before deploying a learned selector.
- [x] Publish C1, C2 and C3 to sairevanth0406/AQOS on main and verify the commits.
- [x] Install llama-cpp-python 0.3.19 in the pilot environment and provision matching weights. The separate native import check still fails with WinError 4551. C7 remains open.
- [ ] Reconcile local Git history with GitHub when direct Git access is available. Browser uploads create separate commit IDs.

## Delivery

C4 includes the application, tests, preflight and README. Check the [main branch history](https://github.com/sairevanth0406/AQOS/commits/main/) for published checkpoint versions.

Update this file when each task passes. Preserve failed runs in the local experiment logs. Pruning, distillation and distributed serving are optional extensions outside this MVP.
