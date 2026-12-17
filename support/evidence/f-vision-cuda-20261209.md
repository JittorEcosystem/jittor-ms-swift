# F 组视觉模板 CUDA 原例

两项测试使用固定上游 MS-Swift 4.5.2 的官方节点及原断言。每个 Jittor Step 使用一张 RTX 4090，JUnit 各记录 1 项通过。

| 官方 pytest node ID | 模型 | Jittor Step | 原生 PyTorch 对照 Step |
|---|---|---|---|
| `tests/test_align/test_template/test_vision.py::test_deepseek_vl` | Janus 1.3B | `251364.0` | `251135.0` |
| `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` | LLaVA-OneVision | `250872.0` | `248096.0` |

上述结果覆盖这两项配置的原例功能（CUDA L1）。[E/F/G 组验收台账](../unit-acceptance-ledger-20261209.md)
