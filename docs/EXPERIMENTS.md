# Research experiments

Run from the repository root in the pilot environment with chat stopped. These commands do not activate a policy.

## Switching

Run `python -m benchmarks.switching --device cpu --variants q4 q8 --repeats 4` and separately repeat with `--device cuda` on an approved host. Use calibrated variants. Review local/switching/RUN/events.jsonl. Four repetitions alternate prompt order and balance both transition directions. Each process handles two independent short prompts with the same loaded model. The timeout covers the pair.

Cold time starts before launching the worker and ends after scoring token counts. Warm time covers the second request inside that process. Release includes serialization, exit and parent polling. Transition time sums previous release and destination cold time. It excludes admission and logging. Never add it to cold latency again. Cold here means a new process, with OS file caching uncontrolled. A skip breaks the transition. Reject partial runs. These short probes do not measure task quality or establish general latency savings.

## Resource contention

Use `python -m benchmarks.pressure --variant q4 --device cpu --mode baseline` then repeat with `--mode cpu` or `--mode ram`. CPU runs one helper at roughly half a core for at most 210 seconds. RAM touches 128 MiB after checking headroom. Each invocation tries one fixed pilot training example. Vary the order across repetitions and compare only successful records under local/pressure with the same device, prompt and variant.

For CUDA use `--device cuda` and NVML. Baseline requires less than 20% GPU utilization. For `--mode gpu`, run a repeatable external GPU workload and document it separately. Two pre-launch readings must fall in [20%, 80%). This observes contention, without generating GPU load. Inference itself affects in-flight utilization. Review sampled utilization and free memory before attributing changes to pressure. Keep skipped runs and failures separate from valid comparisons.
