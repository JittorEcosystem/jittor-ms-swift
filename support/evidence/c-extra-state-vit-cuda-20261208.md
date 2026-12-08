# Extra-state 与 ViT：三项 CUDA 配置原例通过

[中文](c-extra-state-vit-cuda-20261208.md) · [English](c-extra-state-vit-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 ff512877，每个 Step 实际分配 1 张 RTX 4090。保留原模型、精度、算法、源码和断言，setup/call/teardown 均通过；原比较张量均为 cuda:0，候选 fallback 为零。extra-state 显式放置模型、注入与重载适配器及待比较的 safetensors 张量；文件写入仍显式经 CPU。ViT 显式放置模型和原 forward 输入。ModulesToSaveWrapper 构造时原模块的内部卸载不作为全程 GPU-only 证据。

本批仅发布含原框架内数值检查的 L1 功能证据；独立跨框架逐值对齐尚未建立，不记 L2。未声明训练、优化器或恢复 L3。原例没有性能要求，不记 L4。Jittor 实际源码为 `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`，recipe 声明 `2656f4954c50a72e751c86ab014083036d97bcd0`；不证明默认固定版本通过。完整 C 组目标未完成。

| node ID | PyTorch Step | Jittor Step | original CUDA comparisons per backend |
|---|---|---|---|
| `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict` | 247416.0 | 247419.3 | 1 |
| `tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save` | 247416.1 | 247419.4 | 1 |
| `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit` | 247329.0 | 247417.3 | 2 |

[Evidence / 证据](c-extra-state-vit-cuda-20261208.json) · [Extra-state fixture](../../tools/unit_extra_state_cuda/run_gpu_fixture.py) · [ViT fixture](../../tools/unit_vit_cuda/run_gpu_fixture.py).
