# MergedLinear CUDA 配置功能验收

[中文](c-merged-linear-cuda-20261208.md) · [English](c-merged-linear-cuda-20261208.en.md)

`tests/tuners/test_merged_linear.py::TestMergedLinear::test_swift_lora_forward`

固定 MS-Swift 4.5.2 上游 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。独立 PyTorch `246918.0` 与 Jittor `246919.3` 各使用 1 张 RTX 4090，setup/call/teardown 全通过。四次原 allclose 的操作数均为 `cuda:0`，Jittor fallback 为 0 → 0。

设备夹具将模型、预处理输出及新注入的适配器放到 CUDA，不改模型、精度、算法或原断言。先前设备混用失败保留。冻结资产使用已核查的离线解析器；单独公开的设备夹具不构成私有环境的完整复现。

停用后恢复原输出，激活 LoRA 后输出改变，重启后恢复适配输出，合并后按原 atol=1e-4 保持等价；其他原默认值不变。本批发布包含这些框架内数值原断言的 L1 功能证据。未捕获两框架原始输出，不增加独立逐值 L2 对齐主张。原例无训练/恢复或性能要求，不记 L3/L4 通过。其他 C 组节点及整体 101 项目标继续开放。

Jittor 实测源码 `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`；集成声明 recipe 源码 `2656f4954c50a72e751c86ab014083036d97bcd0`。限定结果不证明当前默认固定版本通过。

[结构化证据](c-merged-linear-cuda-20261208.json) · [CUDA 夹具](../../tools/unit_merged_linear_cuda/run_gpu_fixture.py)
