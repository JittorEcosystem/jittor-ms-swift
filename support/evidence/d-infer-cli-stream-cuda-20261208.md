# D 组 CLI 与多模态推理 CUDA 功能 L1

固定上游为 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。本批补齐两个原节点的 Jittor CUDA 功能侧，复用已通过的原生侧；[验证明细](../../docs/validation-d-infer-cli-stream-cuda-20261208.md)记录配置与原件摘要。

| 原始 node ID | 原生侧复用 | Jittor 正式 Step | 功能范围 |
|---|---|---|---|
| `tests/infer/test_main.py::test_cli` | `243442.0` | `247048.0`，1 passed | 默认 Swift 模板，固定 `Hello`、`exit` 单轮交互；实际回复为 “Hello! How can I help you today?” |
| `tests/infer/test_mllm.py::test_stream` | `243429.0` | `247032.0`，1 passed、2 warnings | 原函数两次消费第一个文本流；图像生成器未消费，不计图像流通过 |

两个 Jittor Job 与正式 Step 均为 Slurm `COMPLETED 0:0`，各在 cscg-qh04/s1 实配一张 RTX 4090、8 CPU、96 GiB。730 个模型参数和实际 logits 均在 `cuda:0`；CLI 记录 10 次前向，文本流记录 387 次前向，fallback 均为 0。500 ms 进程树采样峰值分别为 16,552 与 16,772 MiB，仅为瞬态峰值下界，不作性能通过主张。

验收条件包含固定 Qwen2-VL-7B-Instruct 权重版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e`、Jittor 核心 `38696f73a830918593b75053b4a59aa160a46508`、候选 Transformers 4.48.3，以及仓外私有 fixture 和生成位置编码边界修复。修复对齐已通过原生环境的生成入口行为，原测试、请求、权重及断言未改。这些私有桥未作为默认安装包发布，故本记录是上述条件下的官方原例 L1，不证明当前默认依赖开箱即用。

首批不增加独立数值 L2、训练恢复 L3 或性能 L4 信用。非流式 `test_mllm.py::test_infer` 的历史候选失败单独保留；其后续成功见下方补充记录，不由文本流结果外推。全部官方单测支持行仍为部分验证。

## 同日补充：非流式与 Jinja 原例

| 原始 node ID | 原生侧复用 | Jittor 正式 Step | 新增功能范围 |
|---|---|---|---|
| `tests/infer/test_mllm.py::test_infer` | `243418.0` | `247187.0`，1 passed | 原始文本与冻结同字节图像各产生一条非空回复 |
| `tests/infer/test_main.py::test_cli_jinja` | `243440.0` | `247207.1`，1 passed | 原函数显式 Jinja 模板；固定 Hello/exit 后非空回复并退出 |

两项 Job 与 Step 均为 `COMPLETED 0:0`，各在 qh04/s1 实配一张 RTX 4090、8 CPU、96 GiB；730 参数均在 CUDA，logits 在 `cuda:0`，fallback 为 0。非流式记录 268 次前向，Jinja 记录 10 次。非流式使用独立版本的 R6 私有位置编码边界桥；与上文相同，条件必须随结果保留，不证明默认安装包已修复共享工厂或 concat API。此前失败不改记通过。

本页累计覆盖四条原节点的限定 CUDA L1。图像功能信用只来自非流式 `247187.0`，stream 的未消费图像边界保持原样；独立数值 L2 及整组验收仍开放。[验证明细](../../docs/validation-d-infer-cli-stream-cuda-20261208.md)保留两批原件摘要。

## 原例范围复核：两条 MLLM 节点

复核固定测试体（SHA-256 `92b3bf38c51ab5b58a0a631f957259d540dc3eb5123e64b078bbfe3f6ecab7c5`）：两条函数均无数值参考或数值对齐断言，只执行原推理、打印回复及统计。按[原例验收范围](../../docs/testing.md#cuda-acceptance-v2)，不为这两项新增逐 token/logits、PPL 或扩展样本矩阵。既有原体要求在上述限定环境已覆盖；这不是独立数值 L2 通过，也不认证默认固定依赖。

现有完整日志的原输入输出复核中，native `243418.0` 和 Jittor `247187.0` 都回答原文本问题，并将冻结图像描述为蓝眼、蓬松、黑白灰毛色的小猫；措辞及生成长度不同保留，不作逐字一致要求。流式 `243429.0` / `247032.0` 首条打印文本均回应原问题，各累计消费两个文本样本，图像生成器未消费。候选合并 console 中夹有 Transformers cache 警告，不能把该警告当成模型生成文本；现有证据不声称完整流式逐 token 或 logprobs 一致。

本次只完成离线范围与原输出复核，没有新增 GPU 作业、L1 节点数或数值通过信用。两项均不含训练/状态恢复，L3 不适用；无原例性能断言、明确性能要求或加速声明，L4 不适用。私有 fixture、位置编码桥、原警告、历史失败和默认依赖未验边界均保留。[机器可读范围回执](d-mllm-original-scope-20261208.json)的 SHA-256 为 `d24e8ecf18149f331dafaaf0932ca9f5e1f949ead01f168da4e358f20dc42d22`。本结论只覆盖两条 MLLM 节点，不能扩展到整组其他缺项。

## 默认与 Jinja 交互用例的完整验收

2026-12-17 复核了转交 G 组的 `test_cli` 和 `test_cli_jinja`。固定版本的两个函数仅调用推理入口，Jinja 用例显式选择模板后端。默认模板的 PyTorch / Jittor 步骤为 `243442.0` / `247048.0`，Jinja 为 `243440.0` / `247207.1`。四次均使用单张 RTX 4090，通过原例并以 0:0 退出。输入 `Hello` 后均回复 “Hello! How can I help you today?”，随后接受 `exit` 并退出。两次 Jittor 运行各记录 10 次 CUDA 前向，回退为零。

复核了固定输入、原生控制台和设备观测文件的哈希。候选验证器按文本读取控制台，统一换行后两份 SHA-256 均与留存回执一致。两项在上述私有夹具和运行时条件下计入[完整验收](../accepted-unit-nodes.json)。按[原例范围](../../docs/testing.md#cuda-acceptance-v2)，两项均无独立数值指标、训练恢复或性能要求。各层计数不变，默认安装和加速效果未验证。
