# Jittor ms-swift

[Latest bounded CUDA results (2026-11-09)](docs/cuda-results-20261109.en.md)

[中文](README.md) · [Documentation](docs/index.en.md)

Provide a pinned **ms-swift** recipe and validation for **Jittor + jittor.compat**. Retain official `swift sft`, `swift rlhf` and Python APIs; no Swift-private patch is currently required.

## Versions and status

| Component | Compatible version |
|---|---|
| ms-swift | 4.5.2 (pinned official commit) |
| Jittor / jittor-compat | 2.0.2 |
| Transformers / PEFT / Accelerate | 4.57.6 / 0.17.1 / 1.10.1 |
| TRL | 0.26.2 (separate recipe) |
| Integration | 2.0.0.dev1 (development release) |

See [feature and hardware support](docs/support.en.md) for tested configurations, corresponding test results and pending device validation. Host tooling checks and device acceptance are recorded separately.
The [REAL RTX 4090 run and stop record](docs/cuda-evidence/real-4090-run.en.md) is available. Full REAL and FIPO validation is deferred under the 48-hour runtime budget.
The scoped cached-dataset CUDA run is documented in [its runtime record](docs/cached-dataset-runtime.en.md); it does not change overall hardware support or the current 507742d pin.

**HW / Ascend: 19 official tasks have direct-reuse decisions, plus one Ollama export flow; corresponding new-repository tests remain pending.** See the [HW status and handover](docs/legacy-ascend-hw-handover.en.md), [reuse evidence index](support/ascend-direct-reuse.json) and [device matrix](docs/support.en.md). The 646 unavailable historical entries remain explicitly missing.

## Getting started

1. Follow [installation](docs/quickstart.en.md) to install pinned dependencies and activate the frontend without manual patches.
2. Use [official tutorials](docs/upstream-guide.en.md), retaining original APIs and commands.
3. [Validate](docs/testing.en.md), then [benchmark](docs/benchmarks.en.md) real SFT training steps.

## Documentation

| Task | Guide |
|---|---|
| Installation and usage | [Installation and usage](docs/quickstart.en.md) |
| Testing and acceptance | [Testing and acceptance](docs/testing.en.md) |
| Feature and hardware support | [Feature and hardware support](docs/support.en.md) |
| Inspect selected configurations and execution evidence | [Validation records](docs/validation.en.md) |
| HW / Ascend historical reuse and pending validation | [HW status and handover](docs/legacy-ascend-hw-handover.en.md) |
| Cached-dataset CUDA run | [Scoped runtime record](docs/cached-dataset-runtime.en.md) |
| Real training-step benchmarks | [Real training-step benchmarks](docs/benchmarks.en.md) |
| Development and maintenance | [Development and maintenance](docs/development.en.md) |

## Repository layout

```text
jittor_ms_swift/    Version checks; no runtime patches
upstream/           Pinned official tests, static source and provenance
tests/              Local tooling contracts
examples/           Minimal integration example
support/            Scope, evidence and templates
tools/              Validation, benchmark and maintenance tools
docs/               User and maintainer documentation
```

Maintain one repository per downstream project. General computation belongs in Jittor and public Torch semantics in compat. This repository maintains Swift integration and validation tools.

[License](LICENSE.txt) · [Official ms-swift](https://github.com/modelscope/ms-swift)
