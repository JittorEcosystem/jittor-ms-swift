# LoRA 首个 Dropout 原模型前缀验收（2026-12-16）

`tests/export/test_quant.py::test_lora_merge_export_minimal` 的既有 L1 保持。本次只接受首个 q_proj LoRA Dropout 前向返回前缀，新增完整官方节点、唯一 L1 和完整 L2/L3/L4 均为零。

`269539.0` 在一张 RTX 4090 上完成。候选 plain-before／observer／plain-after 三次与复用的 Native `268875.0` 三次自身控制均通过；七份原始数组逐位一致，其中 FP32 CUDA Dropout 输入与输出各为 `[1,140,896]`、125,440 个元素。原解析配置、Trainer 参数、模型资产和依赖身份核对一致，四份归档通过完整性核验。

保留原 gradient_checkpointing=True：原 SwiftMixin 先启用模型检查点和输入梯度，再将 Trainer 同名字段置 False 避免重复启用；此处没有人为关闭原模型路径。停止点为首个 Dropout 返回，training_step_calls=1、dropout_calls=1、global_step=0、optimizer_updates=0，后续训练、合并及导出未执行。

原验收产品源为实验树 `d95ca7246cd7a9784859b3102c2640ae49446882`；对应的限定核心修复后续已发布至 `ece4bfbc079a8f5e2b2c6b0b827ae1625b115234`（[PR19](https://github.com/King-Wood-Shen/jittor/pull/19)），默认安装认证仍未完成。旧 `268875.0` 的 43,467 个输出位差失败保留；本次成功不改写旧记录。独立审计服务器原件 SHA256 为 `e1b97ba32f04e210116edf0b8e227266dd82453094311e7da134d3098d28bee4`。

[JSON](./b-lora-firstdropout-prefix-accepted-20261216.json) · [Previous diagnostic](./b-lora-firstbatch-firstdropout-diagnostic-20261216.md)
