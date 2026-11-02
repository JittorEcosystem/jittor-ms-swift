# Jittor ms-swift

[中文](README.md) · [Documentation](docs/index.en.md)

Provide a pinned **ms-swift** recipe and validation for **Jittor + jittor.compat**. Retain official `swift sft`, `swift rlhf` and Python APIs; no Swift-private patch is currently required.

## Versions and status

| Component | Compatible version |
|---|---|
| ms-swift | 4.5.2 (pinned official commit) |
| Jittor / jittor-compat | 2.0.2 |
| Transformers / PEFT / Accelerate | 4.56.2 / 0.17.1 / 1.10.1 |
| TRL | 0.21.0 (separate recipe) |
| Integration | 2.0.0.dev1 (development release) |

New validation covers host tooling and provenance contracts only; Jittor CPU/CUDA/ROCm/Ascend acceptance remains pending. Main-repository tiny Llama FULL SFT evidence retains its historical baseline and is not a new pass here. See [feature and hardware support](docs/support.en.md).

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

Maintain one repository per downstream project. General computation belongs in Jittor and public Torch semantics in compat. This repository creates no placeholder adapter. Other repositories can reuse its structure but must earn their own acceptance through testing.

[License](LICENSE.txt) · [Official ms-swift](https://github.com/modelscope/ms-swift)
