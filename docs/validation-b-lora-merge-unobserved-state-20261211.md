# B 组 LoRA 合并原例及保存状态复验

`255404.1` 在一张 RTX 4090 上通过固定原例（1 passed），独立读取的 336 项优化器状态全部为 step=2，两类动量有限且非零，scheduler 与 trainer 步数一致。所有 77 个归档文件 SHA 核验通过。

这是已有 L1 的复验及保存状态组件补证，不授予 L2、恢复训练 L3、默认安装或新聚合计数。源码为未发布的 8e831 树；历史六项计数缺口和独立因果归因的限制保留。详见[完整证据](../support/evidence/b-lora-merge-unobserved-state-20261211.md)及[机器回执](../support/evidence/b-lora-merge-unobserved-state-20261211.json)。[English](validation-b-lora-merge-unobserved-state-20261211.en.md)。
