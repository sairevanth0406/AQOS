# AQOS

AQOS selects a local LLM configuration for each request. It checks prompt size, available memory and calibrated model profiles before choosing a GGUF variant and a CPU or CUDA worker. The local web app supports model setup and chat. The benchmark tools compare configurations and train routing predictors from measured trials.

[Progress tracker](SPEC.md) · [Architecture diagrams](diagrams/README.md) · [Design](docs/DESIGN.md) · [Setup and operation](docs/USAGE.md) · [Study instructions](docs/STUDY.md)

## Start the Windows app

Run all commands from the repository root. If you already have a working pilot environment, keep it and your existing model files. For a fresh checkout, follow [Windows setup](docs/USAGE.md#start-the-local-application-on-windows) first.

~~~powershell
$python = ".\local\pilot-env\Scripts\python.exe"
& $python -m uvicorn aqos.app:app --host 127.0.0.1 --port 8000
~~~

Open [AQOS](http://127.0.0.1:8000), review the hardware scan and select the models you want to prepare. Downloads require explicit selection. Keep this single-process server on loopback. Stop it before benchmarking.

## Repository map

| Folder | What you’ll find |
| --- | --- |
| [aqos/](aqos/) | FastAPI app, routing, hardware checks, model setup and inference worker |
| [benchmarks/](benchmarks/) | CPU pilot, paired study, scoring, review tools and offline predictor training |
| [config/](config/) | [Base model bank](config/bank.json) and [optional catalog](config/catalog.json) |
| [data/](data/) | Workloads, candidate prompts, review records, development lock and public holdout receipt |
| [web/](web/) | Browser interface served by FastAPI |
| [tests/](tests/) | Unit tests, fixture trials and optional HTTP integration checks |
| [docs/](docs/) | Setup guide, design decisions and experiment procedures |
| [diagrams/](diagrams/) | High-level and low-level architecture, deployment and runtime flows |

The [30-case pilot](pilot_cases.json) stays at the root because the [frozen scorer](benchmarks/evaluation.py) reads that default path. Keep GGUF files in `models/` and environments, calibration records, private data and runs in `local/`. Both directories are ignored by Git.

## Commands after the folder change

Use `python -m` with the package name instead of running a script by filename. The examples use the PowerShell variable defined above.

| Task | Command |
| --- | --- |
| Check hardware and installed dependencies | `& $python -m aqos.diagnostics` |
| Inspect the model registry | `& $python -m aqos.registry` |
| Verify baseline files offline | `& $python -m aqos.artifacts` |
| Calibrate registered CPU variants | `& $python -m aqos.prepare` |
| Check eligibility for the paired pilot | `& $python -m benchmarks.study --devices both --plan` |
| Run offline tests without model weights | `& $python -m unittest discover -v` |

See [setup and operation](docs/USAGE.md) for dependency installation, optional CUDA setup, API endpoints, troubleshooting and the CPU baseline.

## Research workflows

- **C15 validation** - Run `python -m benchmarks.comparison_report RUN_DIR` on a complete v2 paired study. The [comparison guide](docs/COMPARISON.md) explains the baselines, ablations, uncertainty intervals and evidence limits.

- **Paired study** — Follow the [study guide](docs/STUDY.md) for the default pilot or [expanded inventory](docs/STUDY.md#c124b-expanded-inventory). Check device eligibility before starting trials.
- **Development data** — The [candidate source](data/candidate_cases.json) contains 140 eligible development prompts and 28 retired examples. The [development lock](data/development_lock.json) pins the scorer, splits and budgets. See the [freeze procedure](docs/STUDY.md#c123d-development-freeze) before evaluating changes.
- **CPU baseline** — The [18-case workload](data/workload.json) is separate from the paired study. See [benchmark and retrain](docs/USAGE.md#benchmark-and-retrain) for replay and promotion rules.

AQOS uses frozen inference weights and trains its own routing predictors. Offline predictor reports do not activate a live policy. Fixture results alone cannot establish performance gains.

[Switching and load experiments](docs/EXPERIMENTS.md) · [Opt-in adaptive chat and rollback](docs/EXPERIMENTS.md#adaptive-chat)
