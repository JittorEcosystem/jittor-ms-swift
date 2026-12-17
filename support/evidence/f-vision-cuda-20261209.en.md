# Group F original vision-template tests on CUDA

Both use official nodes and original assertions from the pinned MS-Swift 4.5.2 source. Each Jittor step used one RTX 4090 and recorded one JUnit pass.

| Official pytest node ID | Model | Jittor step | Native PyTorch step |
|---|---|---|---|
| `tests/test_align/test_template/test_vision.py::test_deepseek_vl` | Janus 1.3B | `251364.0` | `251135.0` |
| `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` | LLaVA-OneVision | `250872.0` | `248096.0` |

These results cover the original functional cases for the two configurations (CUDA L1). [E/F/G acceptance ledger](../unit-acceptance-ledger-20261209.en.md)
