# Research experiments

Run from the repository root in the pilot environment with chat stopped. These commands do not activate a policy.

## Switching

Run `python -m benchmarks.switching --device cpu --variants q4 q8 --repeats 4` and separately repeat with `--device cuda` on an approved host. Use calibrated variants. Review local/switching/RUN/events.jsonl. Four repetitions alternate prompt order and balance both transition directions. Each process handles two independent short prompts with the same loaded model. The timeout covers the pair.

Cold time starts before launching the worker and ends after scoring token counts. Warm time covers the second request inside that process. Release includes serialization, exit and parent polling. Transition time sums previous release and destination cold time. It excludes admission and logging. Never add it to cold latency again. Cold here means a new process, with OS file caching uncontrolled. A skip breaks the transition. Reject partial runs. These short probes do not measure task quality or establish general latency savings.
