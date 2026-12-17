# LoRA 当前原配置首次更新 Native 参考（2026-12-16）

`tests/export/test_quant.py::test_lora_merge_export_minimal` 新增的仅是首次 optimizer/scheduler 更新边界的 Native 参考资格，候选侧尚未执行本阶段。既有 L1 保持；新增完整官方节点、唯一 L1 和完整 L2/L3/L4 均为零，默认安装未认证。

`269884.0` 在一张 RTX 4090 上完成并归档。原模型 Qwen2-0.5B、19 条训练样本、seed/data_seed42、BF16 基座、336 份 F32 适配器、原 GC 路径及 max_steps=2 不变，仅在 global_step=1 的原 on_step_end 边界停止。原优化器为 adamw_torch_fused；实际 Native 身份为 Torch CF301／_C819a，Transformers4.56.2、PEFT0.19.1、Accelerate1.16.0。

独立 NumPy 审计重读封存原数组，三轮 plain-before／observer／plain-after 的端点逐位一致、原配置和最终 RNG 一致；336 份参数及完整 Adam m/v/step 状态、336 份 preclip 和 postclip 梯度均核实。实际 loss 为 0.9942354559898376，clip norm 为 8.554240226745605；原 F32 裁剪系数重放与 postclip 原值零位差。实际用于首步的学习率为 0.0001，调度后为 0.00005；保存的 GC=True 与原 Swift 准备后 Trainer 字段=False 分别核实。

新参考的首个 Dropout 输入和输出与此前封存 Native 原件逐位一致。旧 234614 的 adamw_torch 与当前 fused 配置不同，只保留原局部诊断范围，不作为新参考。新参考封存在持久目录，不依赖旧 /tmp；原始模型及大数组留服务器。

此阶段未采集 logits，第二步、完整训练、合并、导出和完整官方原例均未验收。88 秒与整卡采样峰值 1756MiB 只用于调度，不计 L4。独立审计 SHA256：`43fd16f462c0516554a9cf63dce31a386aa9bfcdb4a34453b2983d54c2a395ae`；持久参考 manifest SHA256：`9a5ab197ae77a85eaac366e8775849755dc93ae85b8c6c4b8ded8943203e9dd2`。

[JSON](./b-lora-native-firstupdate-reference-20261216.json) · [First-dropout prefix](./b-lora-firstdropout-prefix-accepted-20261216.md)
