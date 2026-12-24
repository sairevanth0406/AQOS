# AQOS implementation tracker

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
- [ ] Install llama-cpp-python and provision matching model weights. The local preflight found all three files absent. Model downloads were blocked by DNS.
- [ ] Reconcile local Git history with GitHub when direct Git access is available. Browser uploads create separate commit IDs.

## Delivery

C4 includes the application, tests, preflight and README. Check the [main branch history](https://github.com/sairevanth0406/AQOS/commits/main/) for published checkpoint versions.

Update this file when each task passes. Preserve failed runs in the local experiment logs. Pruning, distillation and distributed serving are optional extensions outside this MVP.
