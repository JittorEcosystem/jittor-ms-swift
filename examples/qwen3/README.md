# tiny Qwen3 历史 SFT 配方

[English](README.en.md) · [迁移说明](../../docs/legacy-migration.md)

`legacy-sft.json` 保留原始 manifest 记录的训练参数和恢复边界，供逐项移植。它不是可执行配置：两层合成模型、八行输入、runner 和 observer 尚未迁入。本仓没有自动读取该文件的执行器。

历史协议要求各运行时自身 loss-window 下降和正确恢复，跨运行时浮点差只作诊断；不能换算为当前配套的严格数值验收。它也不代表官方 Qwen3 完整权重或 DeepSeek 通过。
