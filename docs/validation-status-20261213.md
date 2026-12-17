# 官方单测复测进度（2026-12-13）

北京时间 11:41 的快照。[官方单测总进度](validation.md#fully-accepted-unit-tests) · [12 月 12 日快照](validation-status-20261212.md)

完整验收 204/634 项，其中 CUDA 103 项，CPU / 主机 101 项。相比 197 项时的汇总，新增 7 项 CUDA 完整验收，包括 4 项 SDAR、1 项 Reward 导出、最小预训练与 LoRA SFT 各 1 项。[去重验收台账](../support/accepted-unit-nodes.json)

| 用例 | 已核实结果 |
|---|---|
| 训练评估 | PyTorch `260806.0`、Jittor `260840.0` 各用 1 张 RTX 4090。原例 L1 和训练流程 L3 通过，L2 与适用性能验收仍待补。[证据](../support/evidence/a-operator-localization-20261212.md) |
| GPT-OSS 20B | `260931.0` 使用 1 张 RTX 4090。原 pytest JUnit 报 1 项通过，Slurm Step 以 `FAILED 1:0` 结束，仍在核对验收脚本失败原因。 |
| Qwen2.5-Omni 音频 | 独立 PyTorch 基线 `260902.0` 在单卡通过。Jittor `260912.0` 在加载 checkpoint 时触发主机内存上限。仅提高主机内存请求后的单卡复测 `260927.0` 在快照时仍运行。 |
| Ovis2 | 同输入诊断 `260919.0` 使用 1 张 RTX 4090。输入像素逐位一致，1,280 个视觉 token 中 67 个 argmax 不同。进一步的首层单卡追踪 `260934.0` 与原生单卡对照 `260936.0` 均用于诊断，正式原例待验收。 |
