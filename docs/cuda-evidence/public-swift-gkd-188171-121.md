# Public Swift GKD — bounded CUDA validation 188171.121

> Validation passed for the exact two one-step configurations below. This is not acceptance of the complete upstream GKD test suite or formal 151-row count.

- Task: `T04-GKD-public-20261109-v2`; executed nodeid `tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda`; upstream reference `tests/train/test_gkd.py::test_llm` was not directly executed.
- Slurm: parent `188171`, numeric step `188171.121`, 1 GPU, 8 CPU, 48 GiB, `COMPLETED 0:0`, 18m21s. Pytest/JUnit: 1 passed, 0 failed, 0 skipped, fallback delta 0.
- Source: Jittor core `fa124604ffbca11ec2236b647d0725621d5b1298`; compat `f82913e38fbf0487e64a898449a75e1021e520c4`; Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Mapped actual CUDA core SHA256 `daad6b156acb2bc7215b7db16952689981dbae0b058635fa1bac4d7a801e22a7`.
- Adapted configuration: local Qwen2-0.5B student and distinct local teacher, FP32, LoRA, offline four-row text fixture, `beta=0.5`, `lambda=1`, batch 1, max length 128, max completion 32, no vLLM. Each mode ran one optimizer step with finite nonzero loss/LoRA gradient/update, unchanged frozen base, and a distinct fresh-process CUDA checkpoint reload.

| Mode | Adapter SHA256 | Independent reload PID |
|---|---|---|
| full-vocab | `103296429ba9db3d6506ce142587d6b2ae2e3c0fb10417dffb30b950e8ecc9f1` | `3528725` |
| topk16 | `04bede74a54b31a34d1a10dbe402228024d47a5c300d3bcac89b1edafe880319` | `3530176` |

## Raw evidence

All files below were verified locally against the original receipt. Base directory: `/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/T04-GKD-public-20261109-v2/runs/single5-188171-gkd-v2-r3/`. Formal result receipt SHA256: `f7b750772181bd2f2b7eedc1864d76fdf4b65a055053662c444cb9f85dc5c8c5`.

| File | SHA256 |
|---|---|
| `bootstrap.log` | `9e38e2b69fab73c2850f143fcc40c7651efdb569a046d0e6eb0862cad829d8d1` |
| `cache-after-bootstrap.paths` | `f8f96d13687a7708c97d873c8071dfb17a850860f4b2274db77703ed2aa41fff` |
| `cache-after-test.paths` | `312252579974dee91d19b2556d51b4d5c27434e5d440c281fb7acdd3a345ca93` |
| `core-bootstrap.json` | `d360508318bd62c2e02285641c7626a4d4caa7a68b6550e255ef7dad10df6fcd` |
| `core-identity-before.json` | `ff82d0a7518d27a88d15fb640f86cc765592c652722c58af7b8f07a069072864` |
| `core-identity-after.json` | `ff82d0a7518d27a88d15fb640f86cc765592c652722c58af7b8f07a069072864` |
| `gkd-runtime-trace.jsonl` | `e374a2219d3c8c11c1607780fb136af5b58a164027456f4d6e636792d1012a59` |
| `identity-before.json` | `928bce241adcee626fef6092a84039a677e01d32fb706db99fbc09c4b2116c22` |
| `junit.xml` | `e619b3575791dbde673698c9b54c585aa9c8a8a28ba0e341e82681893d6a7a30` |
| `new-cache-paths.txt` | `0627e799f93a6bbb6e67f084c2faaf85385dcacca06cd31e355c28f652c21969` |
| `pytest-exit-code.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `pytest.log` | `b28fcd3f159d8182119f8b3f7f5d4e3074a93c601adea8f8956c4247a4aedbba` |
| `runtime.txt` | `4fe505c4882850b812941c3797cd0e05d61994d229d87914ca8f97da6713eb7e` |

The receipt also verifies all 20 checkpoint files and the task-local observer/test files. Earlier `188171.117` remains `FAILED 1:0`; its failure manifest SHA256 is `21939efff4f706fc2ecab44cc50347faa18327d8ac6ba0cc49777309797eaafa`. No new personal implementation commit was produced by this task-local observer repair.

Coverage excludes the full upstream `test_llm`, larger models, longer training, multi-GPU, non-FP32 precision, and other GKD configurations. The formal 151-row count awaits separate row-by-row reconciliation.

## Test source

The [exact validated test, helpers and four-row fixture](../../tools/cuda_validation/gkd/README.md) are now included in this repository. The original CUDA step proves the original task-local bytes; relocation was not separately run.
