# A组 Qwen3 正确生成模式参考与数值缺项

[机器记录](a-qwen3-greedy-reference-20261212.json)。实际 **257281.0，单张 RTX 4090**，源码 fa1a497；Job 为 FAILED／21:0，失败来自数值与覆盖门禁。Native、Jittor 控制组及观察组的原 Swift/Jinja 断言均通过。

采集器保留原 `generate` 签名，原 Swift 自动传入 `use_model_defaults=False`；四次调用最终均为 greedy。Native 四次序列逐字节复现裸例 253416.0，154 份完整 logits 向量（约44.9 MiB）在固定入口内归档后才启动 Jittor。Jittor 控制组与观察组的输入、生成配置、完整序列及参数／buffer 状态一致；399 份参数与 Native 身份一致，唯一 RoPE buffer 在既有 float32 容差内，不冒认逐字节相同。

数值缺项没有闭合。首个原始13-token prefill的真实输入、attention mask、position IDs、cache position与DynamicCache身份一致；151936份logits中，87418份超出固定Torch BF16诊断界限，92459份超出附加0.01/0.01观察界限，最大绝对差0.3125、相对L2约0.02012。两端首选token均为108386。第二／四次请求从第46个解码位置（从0计）起前缀不再一致，之后不比较不同输入的logits。

这些诊断界限不充当通用整模型质量预算。原例通过不等于数值通过；本轮不增加L1、L2、L4或完整节点计数，仍为完整42、剩余66。旧采样路径的失败与独立算子证据按[范围更正](a-gpu-unit-runtime-journal-20261212.md)保留。后续使用本次真实13-token首步作为新定位门禁，先严格复现各端原输出，再定位算子；不为复制某端舍入而任意修改RMSNorm、argmax或容差。
