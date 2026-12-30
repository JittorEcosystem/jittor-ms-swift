# Qwen2-0.5B · CUDA 断点续训

`tests/train/test_sft.py::test_resume_from_checkpoint` · `ff512877` · Qwen2-0.5B · Transformers 4.56.2 · PEFT 0.17.1

[原例与历史证据](a-sft-originals-20261208.md) 中，234525.0 和 244238.0 分别运行未改动的原生与候选原例，训练、恢复和推理通过 L1/L3。278277.0 在 cscg-qh04 单张 RTX 4090 上复用第 10 步适配器，输入 26 个词元，末位置 151,936 个 logits 全部逐位相同。原比较器回执 SHA256 为 `fe5a4250bf70d8ae5a55cd0a867b0f93c4d62801801ad37989a742fdc511d78e`。

下列训练对照补齐恢复段 L2，L4 不适用。304670.0 在 cscg-qh04 的原生阶段退出 0，随后旧候选因缺少 SummaryWriter 失败，仅复用原生阶段。306843.0 在 cscg-qh13 用时 1,333 秒，候选回读 13 条 TensorBoard 事件。随机状态转换保留 Python 与 NumPy 状态，验证 4,096 个 CPU 抽样和末游标，恢复 CUDA 种子 42 和偏移 17,568。结论限定于已验证的检查点转换路径。

原生 304670.0 和候选 306843.0 各使用一张 RTX 4090。复用第 5 步检查点，转换原生随机状态文件的存储格式，由训练器恢复，未手动指定微批偏移。两端起始 336 个适配器张量、1,008 个优化器状态、20 个微批输入和每批前后 CUDA 随机状态完全一致。五次更新后候选回退为零。候选采集报告 SHA256 为 `f5dbc1d97eb4e4cda9db7540a9578477b799e17956deb9af8eaf2085fdb21f9d`。

| 对照 / Comparison | 最大绝对差 / Max absolute error | 超差元素 / Outside atol=rtol=0.01 |
|---|---:|---:|
| 20 losses | 0.00153655 | 0 |
| 20 × 336 gradients | 0.00469971 | 0 |
| 336 final adapter tensors | 0.00004727 | 0 |
| 336 optimizer steps | 0 | 0 |
| 336 first moments | 0.00036553 | 0 |
| 336 second moments | 0.00000642 | 0 |

梯度中 54,738 个位置仅一端为零。调度器的 verbose 和 _is_initial 字段存在版本差异。采集 JUnit 只标识数值采集成功。同卡冻结前向沿用 278277.0 的独立通过记录。
