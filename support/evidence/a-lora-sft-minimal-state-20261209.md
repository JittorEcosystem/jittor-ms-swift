# 原两步 LoRA SFT 的保存与 CUDA 推理验收

范围仅为 [MS-Swift 4.5.2 `ff512877` 的 `tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py#L425) 在记录的任务局部 CUDA 环境中的原例。本记录授予 L1/L3；[机器可读证据](a-lora-sft-minimal-state-20261209.json)保存源码、观察器、状态和输出哈希。L2 与默认依赖环境未认证。

候选沿用已发布的 [Jittor 源码 `20a684b2`](https://github.com/King-Wood-Shen/jittor/commit/20a684b22332f1909e89b0ac3b0a485d46274238)，基于 `14ddb23e`，仅复用已有公共单 worker 预取修复 `e3304d0b`。本批没有新增生产运行时或数学改动。原测试和断言保持不变；只读观察器记录 Trainer 状态与实际推理调用。独立原生原例 `190689.89` 直接复用。

| 验收项 | 已核实事实 |
|---|---|
| 原始执行 | `251923.0`，cscg-qh15，1 张 RTX 4090、8 CPU、64 GiB；原 pytest 1 passed；正式 Step、根作业及 derived exit 均为 0:0 |
| 完整更新 | 2 次更新、2 个 microstep；全部 336 份状态逐步对应 global step；训练入口梯度开启，准备后的训练张量在 cuda:0 |
| 保存 | checkpoint 2；每处 336 份 adapter 有限，保存的优化器步数匹配；规定比较边界内 336 份 adapter 改变 |
| 原推理 | 1 条结果、1 次实际 CUDA 推理事件；模型参数及返回张量在 cuda:0，fallback 0 |
| 显存采样 | 641 个整卡采样，峰值 2532 MiB；仅用于排程，不作为同步性能结论 |

保留原 Qwen2-0.5B、Alpaca-GPT4-zh #20、batch 1、梯度累积 1、两次更新、save_steps=2、split 0.01 和原 InferArguments 调用。已有模型全部 11 文件按固定 ModelScope revision 核 SHA256，并与 JSON 所列 HF revision 交叉核对；未下载权重或替换模型。checkpoint-2 的 adapter、optimizer、scheduler、RNG、trainer 和 args 文件完整；以 map_location=cuda:0 实际读取优化器后，672 份 moment 张量和 336 份计数张量均在 CUDA，moment 有限。全部 336 份 adapter 较实际观测的初始状态改变。

只读 Template.generate 观察器捕获最终 PEFT 模型参数、原 input_ids/attention_mask 及返回 sequences 均在 cuda:0。原推理完成 1 条验证消息，27 个 prompt token、292 个生成 token。归档原生原例在相同验证消息和标签上生成 12 个 token，两份独立训练模型的回复不同；初始 LoRA、训练 batch、dropout 和轨迹没有匹配，不能授予 L2。此前 `190689.91` 训练路径证据保留，本次补齐 checkpoint 字节和推理设备证据。

原例没有 resume 或性能断言，不新增恢复场景或 L4 要求；耗时和显存仅用于排程。

不认证仓库默认 pin、整库、其他模型或多 worker，不代表全部官方清单完成。复用的更广 core 套件先前为 1574 通过、6 失败、4 跳过，后续仅重验 manifest/layout，未重跑或认证完整套件。原始日志、模型、完整初始状态哈希和 checkpoint 在仓外保留。详见[验收页](../../docs/validation-a-lora-sft-minimal-state-20261209.md)。


该节点已在历史执行批次的 CUDA L1 聚合中，本批补齐先前缺失的保存和推理设备证据，不重复增加 L1 节点数。
