# B 组分类对齐：原流程 L1 与适用训练 L3

固定 MS-Swift 4.5.2 `ff512877` 的 `tests/test_align/test_cls.py::test_llm`，完整原例 L1 复用 Native `253452.0` 与候选 `254195.2`。原函数的三个分类配置和一个生成配置共四次训练、八次推理不变；每次训练 batch=4、梯度累积=4、epoch=1、max_length=512、save_steps=100，实际各完成112次更新。八次推理每次200条，原例只计算/打印准确率，没有固定准确率阈值。

旧归档前三配置的 checkpoint-100/112 保留完整；第四配置旧 optimizer/scheduler 负载遗漏，哈希不能恢复原件。`255394.2` 在单张 RTX4090 按原第四配置从初始化重跑112步并保存全部负载；它不是新的完整官方 pytest，也不是旧负载恢复。新 adapter 与旧两份 SHA 不同，因此实际重跑原 batch=1/16 两组各200条推理，分别181/200、180/200；未复用不相同 adapter 的旧推理。Job与Step均COMPLETED0:0，73文件共107,999,787字节逐项SHA核验。

四配置实际可训练张量数337/337/148/336，全部从初始化到最终参数变化，checkpoint-112与现场最终参数逐项相符。八个checkpoint共2,316项优化器状态观察全部实际读到step100/112，两类动量均有限并变化，scheduler步数、计数和学习率与optimizer一致；原负载SHA不变。前三配置继续复用，仅补第四配置缺项。受限NumPy读取器不导入Torch/Jittor，8项既有边界检查保留，读取器SHA为`cc9cbc5910a25206683ff777159358f905edf26dfe0e8ee268039ce5c05c4019`。

尾段参数变化数为337/337/147/336：BERT的一个BF16 `classifier.bias` 在100→112位模式未变，但其优化器计数/两类动量推进，初始化到最终参数已变。原例没有要求每个张量每个子区间逐位变化。使用真实末步动量与原余弦学习率的参考更新量约5.2–7.5e-10，小于BF16半间隔9.54e-7，构成真实更新可不改变位模式的例证；它不证明101–112每步的数值路径。该事实如实保留，不据此修改模型dtype、原断言或数值容差。

组合核对完整原流程、真实更新、数值化保存状态、现场/保存参数一致性和checkpoint推理后，仅授予原例训练/保存/推理范围的L3。原函数没有resume调用；断点续训、RNG恢复、Native Torch文件互操作性均未验证。Native `weights_only` protocol4 FRAME限制不证明原件损坏或互操作通过。独立数值/梯度L2仍未验收；原L4不适用，耗时仅调度。源码为未发布tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` / core `c617485…`，不是可安装commit，默认安装未认证。

本次只增加一个适用L3；已有L1不重计，完整节点与aggregate_full不变。历史缺失原件和CPU验证器的路径、F32-only假设失败保留；后续读取器按原BF16做无损位扩展，未更改GPU原件。详见[机器回执](b-cls-alignment-original-l1-20261211.json)及[验证摘要](../../docs/validation-b-cls-alignment-l1-20261211.md)。[English](b-cls-alignment-original-l1-20261211.en.md)。
