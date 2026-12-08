# D 组 CLI 与文本流 CUDA 功能 L1

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。本批补齐两个原节点的 Jittor CUDA 功能侧，复用已通过的原生侧；[验证明细](../../docs/validation-d-infer-cli-stream-cuda-20261208.md)记录配置与原件摘要。

| 原始 node ID | 原生侧复用 | Jittor 正式 Step | 功能范围 |
|---|---|---|---|
| `tests/infer/test_main.py::test_cli` | `243442.0` | `247048.0`，1 passed | 默认 Swift 模板，固定 `Hello`、`exit` 单轮交互；实际回复为 “Hello! How can I help you today?” |
| `tests/infer/test_mllm.py::test_stream` | `243429.0` | `247032.0`，1 passed、2 warnings | 原函数两次消费第一个文本流；图像生成器未消费，不计图像流通过 |

两个 Jittor Job 与正式 Step 均为 Slurm `COMPLETED 0:0`，各在 cscg-qh04/s1 实配一张 RTX 4090、8 CPU、96 GiB。730 个模型参数和实际 logits 均在 `cuda:0`；CLI 记录 10 次前向，文本流记录 387 次前向，fallback 均为 0。500 ms 进程树采样峰值分别为 16,552 与 16,772 MiB，仅为瞬态峰值下界，不作性能通过主张。

验收条件包含固定 Qwen2-VL-7B-Instruct 权重版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`、Jittor 核心 `38696f73a830918593b75053b4a59aa160a46508`、候选 Transformers 4.48.3，以及仓外私有 fixture 和生成位置编码边界修复。修复对齐已通过原生环境的生成入口行为，原测试、请求、权重及断言未改。这些私有桥未作为默认安装包发布，故本记录是上述条件下的官方原例 L1，不证明当前默认依赖开箱即用。

本批不增加独立数值 L2、训练恢复 L3 或性能 L4 信用。非流式 `test_mllm.py::test_infer` 的候选失败单独保留；不得从文本流通过外推图像推理或整组完成。全部官方单测支持行仍为部分验证。
