# PEFT 重载、AdaLoRA 与 dtype：三项 CUDA 配置原例通过

[中文](c-peft-reload-cuda-20261208.md) · [English](c-peft-reload-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。原生与候选每个 Step 分配 1 张 RTX 4090。原 setup/call/teardown 均通过；原 isclose 操作数均为 cuda:0，候选 fallback 为零。仅将 Sbert 构造、prepare/reload 和 PeftModel 重载后的模型显式放到 CUDA，保留原源码、模型、精度、算法和断言。每项独立进程，隔离原例对 PeftConfigMixin 的全局修改。

本批发布含原有框架内数值及 dtype 断言的 L1 功能证据，不宣称独立跨框架逐值对齐或优化器/训练/恢复验收。原例未要求性能，不记 L4 通过。此前原生启动参数缺失、未进入测试的失败保留，不计通过。完整 C 组 GPU 目标继续未完成。

| node ID | PyTorch Step | Jittor Step | original CUDA isclose per backend |
|---|---|---|---|
| `tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft` | 247099.0 | 247122.0 | 72 |
| `tests/tuners/test_peft.py::TestPeft::test_peft_adalora_injection` | 247099.1 | 247122.1 | 346 |
| `tests/tuners/test_peft.py::TestPeft::test_peft_lora_dtype` | 247099.2 | 247122.2 | 274 |

Jittor actual source `54ebc4811be472db3816185bb03e17cae02b9b05`; declared recipe `2656f4954c50a72e751c86ab014083036d97bcd0`. 候选第一步包含首次导入/编译及第一个正式原例，并非单独预检；不证明默认固定版本通过。

[Evidence / 证据](c-peft-reload-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_peft3_cuda/run_gpu_fixture.py).
