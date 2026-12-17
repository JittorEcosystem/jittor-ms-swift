# Swift 保存重载：五项 CUDA 配置原例

[中文](c-swift-state-cuda-20261208.md) · [English](c-swift-state-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。独立双后端 setup/call/teardown 均通过，每个 Step 使用 1 张 RTX 4090。模型及注入/重载后参数均记录在 cuda:0，Jittor fallback 为零。夹具保留原源码、模型、精度、算法和断言。

本批发布五项 L1 功能结果：FP32 注入有 73 次原 CUDA 张量比较，成功 PEFT 转换有 432 次。不声称独立跨框架逐值 L2 对齐。mix/param 两项没有数值断言；原 except 也会捕获其自身 assertTrue(False)，所以通过不能独立证明转换被正确拒绝。原例不训练/恢复，不记 L3 或 L4 性能通过。

BF16 注入在候选 Step 247109.4 的首次重载 allclose 失败，继续开放；多适配器切换仍待正确的 meta 支持。公开夹具覆盖七项供审查，但本批仅下面五项有双端通过证据。

| node ID | PyTorch Step | Jittor Step |
|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection` | 247100.0 | 247109.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix` | 247100.2 | 247110.3 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param` | 247100.3 | 247110.4 |
| `tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_ok` | 247100.4 | 247110.5 |
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters` | 247100.5 | 247308.3 |

Jittor source `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`. 不证明默认固定版本通过，完整 C 组目标继续未完成。

[Evidence / 证据](c-swift-state-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_swift_state_cuda/run_gpu_fixture.py).
