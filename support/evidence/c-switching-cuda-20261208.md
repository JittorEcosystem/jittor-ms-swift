# 多适配器切换：CUDA 原例功能通过

[中文](c-switching-cuda-20261208.md) · [English](c-switching-cuda-20261208.en.md)

复用独立原生 PyTorch 247100.6；Jittor 248811.3 在 qh04 的 setup/call/teardown 全部通过，各 Step 分配 1 张 RTX 4090。双端均在 cuda:0 执行原第 475、482 行两次 allclose，候选 fallback 始终为零。保留原模型、精度、初始化、断言、适配器切换和 meta 卸载，仅显式放置模型、输入及适配器设备。

候选实际源码为 0de4584ce2be7d824ab7494333fec8ecfdf5f335，recipe 声明为 2656f4954c50a72e751c86ab014083036d97bcd0。本批发布限定 L1 功能证据。原始 logits 已保留，独立跨框架 L2 尚未验收。原例没有 loss/backward/optimizer 或性能阈值。不覆盖 USE_UNIQUE_THREAD=0 的可选线程分支，仅覆盖默认线程配置。共享运行时 PR3 仍为 Draft，默认固定版本验收尚未完成，C 组目标保持未完成。

`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters_switching`

[Evidence / 证据](c-switching-cuda-20261208.json) · [CUDA fixture](../../tools/unit_swift_switching_cuda/run_gpu_fixture.py).
