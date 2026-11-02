# Validation records

[中文](validation.md) · [English](validation.en.md)

Generated from the same scope and evidence as the support matrix. Each task has a stable section. A recorded run is not automatically numerical acceptance.

[Support matrix](support.en.md) · [Testing](testing.en.md)

## Unit tests and current acceptance

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Recorded host contracts: 51 passed, 0 skipped; no numerical/device acceptance.

Measured host selection: `tests/test_contracts.py`, `tests/test_acceptance_text.py`

## Acceptance criteria

**Unverified** means no matching evidence, or evidence lacks the required depth; it does not mean unsupported. Host tests validate fixtures, adapters and tooling only. A bounded accepted cell covers only its recorded nodes and assertions: it is not automatically L2 or L3.

| Level | Required evidence |
|---|---|
| L1: runs | Real official API completes without errors; import success alone is insufficient. No numerical-equivalence claim. |
| L2: numerical parity | Independent native PyTorch environment; same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every relevant input and parameter gradient, including None/zero/NaN/Inf masks. Declare dtype-specific atol/rtol before execution; equality is not necessarily bitwise. |
| L3: training/state parity | Multiple steps: loss, parameters and optimizer-state trajectories; checkpoint save/restore where claimed. |
| L4: performance acceptance | Synchronize execution, use realistic declared sizes, compare speed and peak memory against an independent baseline with a declared acceptance threshold; timing alone does not qualify. |

Every applicable level requires actual per-node tensor placement on the declared physical device and zero fallback. A parent-process probe is not worker/node proof. CPU, CUDA, ROCm and Ascend results are independent; one board/dtype/model does not accept an entire family. Inference or non-differentiable features may mark backward not applicable only with a specific reason.

Status meanings: **supported** is bounded by linked evidence; **partial** has explicit limits; **unsupported** requires a known incompatibility; **blocked** describes a recorded prerequisite or unresolved failure, not a pass (retain unverified/limitations until resolved); **not applicable** requires a reason. L1–L4 are acceptance definitions, not newly awarded badges.

**Representative-configuration acceptance**: Before execution, choose a representative script, model/checkpoint, dtype, device, tolerances and target acceptance level that the current hardware can run, then compare against an independent native PyTorch reference with the same configuration. Metric tasks may omit a model/checkpoint but must identify the metric, inputs and state. Passing every script or model in a directory is not required. Unselected configurations or those without suitable hardware remain unverified, are not failures and do not block acceptance of the selected representative configuration. A pass applies only to the recorded configuration, not other models. “Partial” describes limited task coverage, not failure of the representative configuration.

The table combines one unit-test summary with executable official scripts/CLI entries. Required assets and dependencies follow the pinned source. A module row does not assert every parameterized node passed.



<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-megatron-export-py"></a>

## Megatron Export

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-megatron-pt-py"></a>

## Megatron Pretraining

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-megatron-rlhf-py"></a>

## Megatron Preference and reinforcement learning

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-megatron-sft-py"></a>

## Megatron Supervised fine-tuning

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-app-py"></a>

## Application interaction

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-deploy-py"></a>

## Deployment

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-eval-py"></a>

## Evaluation

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-export-py"></a>

## Export

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-infer-py"></a>

## Inference

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-merge-lora-py"></a>

## LoRA merging

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-pt-py"></a>

## Pretraining

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-rlhf-py"></a>

## Preference and reinforcement learning

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-rollout-py"></a>

## Rollout service

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-sample-py"></a>

## Sample generation

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-sft-py"></a>

## Supervised fine-tuning

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="swift-cli-web-ui-py"></a>

## Web interface

[Official task](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | All configurations unverified |
| CUDA | No configuration recorded | Unverified | — | All configurations unverified |
| ROCM | No configuration recorded | Unverified | — | All configurations unverified |
| ASCEND | No configuration recorded | Unverified | — | All configurations unverified |

<a id="execution-results"></a>

## Execution summaries

No official candidate execution is registered. Host/source checks are not model or hardware acceptance.

