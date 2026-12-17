# Adapter 与 PEFT LoRA CUDA 配置功能验收

[中文](c-adapter-peft-cuda-20261208.md) · [English](c-adapter-peft-cuda-20261208.en.md)

固定 MS-Swift 4.5.2 `ff512877`。以下各 Step 独占 1 张 RTX 4090，setup/call/teardown 均通过；原比较断言操作数均为 cuda:0，Jittor fallback 均为 0 → 0。

| 官方 node ID | PyTorch Step | Jittor Step | 每后端原断言 |
|---|---|---|---|
| `tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward` | 246938.0 | 246984.3 | 3 次 allclose |
| `tests/tuners/test_peft.py::TestPeft::test_peft_lora_injection` | 246894.1 | 246955.0 | 274 次 isclose |

仅配置模型与输入的 CUDA 放置，保留原模型、精度、算法及断言。Adapter 记录不声称完整追踪原生后端注入后所有参数。PEFT 首次提交因父子 Step 时限不匹配而未运行，修正调度脚本后完成；原始失败保留。原生 PEFT Step 的通过独立于同作业另一个失败节点。

本批发布 L1 功能结果及原有框架内数值断言，不增加独立跨框架逐值 L2 或 L4 性能主张。原例无训练/恢复要求。Jittor 实测源码：Adapter `1da1b1c5e1b572493fd71e52b61f7ff863c2e98a`，PEFT `54ebc4811be472db3816185bb03e17cae02b9b05`；声明 recipe 为 `2656f4954c50a72e751c86ab014083036d97bcd0`。这些限定配置不证明默认固定版本通过。其余 C 组项目与整体 101 项目标继续开放。

[结构化证据与原始文件哈希](c-adapter-peft-cuda-20261208.json) · [Adapter 设备夹具](../../tools/unit_adapter_peft_cuda/adapter.py) · [PEFT 设备夹具](../../tools/unit_adapter_peft_cuda/peft.py)。冻结资产及完整私有调度环境不随设备夹具公开。
