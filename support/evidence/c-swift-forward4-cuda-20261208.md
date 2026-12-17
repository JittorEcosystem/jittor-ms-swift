# Swift LoRA / Prompt / ResTuner / Side CUDA 功能验收

[中文](c-swift-forward4-cuda-20261208.md) · [English](c-swift-forward4-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。显式 CUDA 设备夹具保留原模型、精度、算法及断言。每个 Step 使用 1 张 RTX 4090；setup/call/teardown 和三次原 allclose 均通过，操作数均为 cuda:0；Jittor fallback 为零。

本批发布 L1 功能结果。已捕获的原始模型/停用后输出在跨框架比较中对齐，最大绝对差小于 4.8e-7；激活适配器后的输出最大差为 0.4862。两端适配器初始权重未同步，仅凭这些轨迹不能确定根因，也不能记完整 L2 通过；仍需共享初始化的受控比较。不记训练/恢复或 L4 性能通过，整体 C 组目标继续未完成。

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward` | 247033.0 | 247052.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward` | 247033.1 | 247052.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward` | 247033.2 | 247052.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert` | 247033.3 | 247052.6 |

Jittor actual source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe source `2656f4954c50a72e751c86ab014083036d97bcd0`. 限定配置不证明默认固定版本通过。

[Evidence / 证据](c-swift-forward4-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_swift_forward4_cuda/run_gpu_fixture.py).

后续：共享初始化的受控 L1/L2 对照现已通过；本历史差异保留原状。[Evidence / 证据](c-swift-forward4-l2-cuda-20261208.md).
