# Research experiments

Run from the repository root in the pilot environment with chat stopped. These commands do not activate a policy.

## Switching

Run `python -m benchmarks.switching --device cpu --variants q4 q8 --repeats 4` and separately repeat with `--device cuda` on an approved host. Use calibrated variants. Review local/switching/RUN/events.jsonl. Four repetitions alternate prompt order and balance both transition directions. Each process handles two independent short prompts with the same loaded model. The timeout covers the pair.

Cold time starts before launching the worker and ends after scoring token counts. Warm time covers the second request inside that process. Release includes serialization, exit and parent polling. Transition time sums previous release and destination cold time. It excludes admission and logging. Never add it to cold latency again. Cold here means a new process, with OS file caching uncontrolled. A skip breaks the transition. Reject partial runs. These short probes do not measure task quality or establish general latency savings.

## Resource contention

Use `python -m benchmarks.pressure --variant q4 --device cpu --mode baseline` then repeat with `--mode cpu` or `--mode ram`. CPU runs one helper at roughly half a core for at most 210 seconds. RAM touches 128 MiB after checking headroom. Each invocation tries one fixed pilot training example. Vary the order across repetitions and compare only successful records under local/pressure with the same device, prompt and variant.

For CUDA use `--device cuda` and NVML. Baseline requires less than 20% GPU utilization. For `--mode gpu`, run a repeatable external GPU workload and document it separately. Two pre-launch readings must fall in [20%, 80%). This observes contention, without generating GPU load. Inference itself affects in-flight utilization. Review sampled utilization and free memory before attributing changes to pressure. Keep skipped runs and failures separate from valid comparisons.

## Offline optimization

Run `python -m benchmarks.predictors RUN_DIR` on a complete study. The predictor report retains the original optimizer and compares balanced, quality and latency profiles on the same validation groups. Ranking uses the original admission list, host limits and CUDA reserves. It subtracts normalized time, pressure-weighted memory use and failure risk from weighted quality. The weights are experimental. Each choice records its terms. Invalid estimates passed into the ranker return the first feasible heuristic choice. No eligible configuration means abstention.

For a separate sensitivity check run `python -m benchmarks.optimizer RUN_DIR EVENTS_FILE --current q4@cpu`. Use the switching events from the same host, runtime and model as the paired replay. Confirm those conditions manually before comparing. The command checks the artifact digest and both prompt orders. It assumes a fixed resident for every eligible validation group, subtracts the median observed cold-minus-warm difference for reuse (floored at zero seconds), and adds release time only for replacement. These short-prompt estimates are hypothetical. Do not treat residence_scenario.json as measured performance or deployment evidence. Neither command changes chat, promotes a policy or trains on held-out answers.

## Versioned predictors

Run `python -m benchmarks.predictors RUN_DIR --export` for a complete paired v2 study. Export rejects skips, errors, GPU warnings and altered split assignments. Review predictor_report.json. The bundle ID is the SHA-256 of the JSON under local/predictors. Files contain fitted numeric trees, feature schema, hardware profiles, inventory and provenance hashes. Keep them private. The exporter checks prediction parity on all observations before writing. The hash checks integrity, not provenance. Use only your own reviewed studies.

A profile qualifies only with zero validation failures, quality at least that of the heuristic and a higher mean score than the heuristic and every fixed configuration. This gate is preliminary. It cannot establish generalization. An empty eligible_profiles list is a valid research outcome. Export never enables routing.
