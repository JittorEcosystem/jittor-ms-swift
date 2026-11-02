# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Recorded Jittor official-test runs: 0; fully passed node/hardware combinations: 0. These are recorded executions, not automatic numerical acceptance. Native PyTorch-only smoke and historical runs do not count as current Jittor runs.

[Test scope and reproducible commands](testing.en.md) · `python tools/run_host_tests.py`

Host contracts: 51 passed, 0 skipped; no numerical/device acceptance.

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

The table combines one unit-test summary with executable official scripts/CLI entries. Required assets and dependencies follow the pinned source. A module row does not assert every parameterized node passed.

## Tests and examples

Only official candidate evidence contributes to the test summary. Passing selected nodes does not accept every behavior in a module.

| Item | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | Unverified | Unverified | Unverified | Unverified |
| [swift/cli/_megatron/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py) | unverified | unverified | unverified | unverified |
| [swift/cli/_megatron/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py) | unverified | unverified | unverified | unverified |
| [swift/cli/app.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py) | unverified | unverified | unverified | unverified |
| [swift/cli/deploy.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py) | unverified | unverified | unverified | unverified |
| [swift/cli/eval.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py) | unverified | unverified | unverified | unverified |
| [swift/cli/export.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py) | unverified | unverified | unverified | unverified |
| [swift/cli/infer.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py) | unverified | unverified | unverified | unverified |
| [swift/cli/merge_lora.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py) | unverified | unverified | unverified | unverified |
| [swift/cli/pt.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py) | unverified | unverified | unverified | unverified |
| [swift/cli/rlhf.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py) | unverified | unverified | unverified | unverified |
| [swift/cli/rollout.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py) | unverified | unverified | unverified | unverified |
| [swift/cli/sample.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py) | unverified | unverified | unverified | unverified |
| [swift/cli/sft.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py) | unverified | unverified | unverified | unverified |
| [swift/cli/web_ui.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py) | unverified | unverified | unverified | unverified |
