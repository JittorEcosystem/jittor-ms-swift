# NEFT / NEFT-LoRA CUDA 配置功能验收

[中文](c-neft-cuda-20261208.md) · [English](c-neft-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877。原生与候选每个 Step 使用 1 张 RTX 4090。两项原例 setup/call/teardown 全通过；原比较操作数均为 cuda:0，Jittor fallback 为零。

显式夹具将原模型、输入、注入和重载后的适配器放到 CUDA。原模型 ID、精度、NEFT/LoRA 算法与断言不变，复用精确冻结 BERT/StructBERT 资产，每项原例独立进程。本批发布含原有框架内数值断言的双端 L1 功能证据。尚未建立独立跨框架逐值输出对齐；不记优化器/训练/恢复或 L4 性能通过。完整 C 组目标继续未完成。

| node ID | PyTorch Step | Jittor Step | allclose / isclose per backend |
|---|---|---|---|
| `tests/tuners/test_neft.py::TestNEFT::test_neft` | 247008.0 | 247018.0 | 2 / 398 |
| `tests/tuners/test_neft.py::TestNEFT::test_neft_lora` | 247008.1 | 247018.1 | 5 / 72 |

Jittor actual source `54ebc4811be472db3816185bb03e17cae02b9b05`; declared recipe source `2656f4954c50a72e751c86ab014083036d97bcd0`. 实际来源由 Slurm HEAD 守卫及加载的 shim 路径核对；recipe 字段单独不证明实际来源，不证明当前默认固定版本通过。

[Evidence / 证据](c-neft-cuda-20261208.json) · [CUDA fixture / 设备夹具](../../tools/unit_neft_cuda/run_gpu_fixture.py).
