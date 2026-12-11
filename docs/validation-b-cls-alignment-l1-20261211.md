# B 组分类对齐原流程 L1 验证

[证据与完整适用范围](../support/evidence/b-cls-alignment-original-l1-20261211.md) · [公开字段](../support/evidence/b-cls-alignment-original-l1-20261211.json) · [去重验收统计](validation.md#fully-accepted-unit-tests)

候选`254195.2`在一张RTX 4090完成未改动的ff512877 `tests/test_align/test_cls.py::test_llm`：1 passed、0 skipped、退出0、fallback0；Native `253452.0`直接复用。三个模型ID的四个原训练配置各112步、可训练参数汇总哈希均变化，八次原推理各200条。原函数打印准确率，没有固定准确率门槛断言。

候选为含clip-norm等产品源码修复的未发布tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`，不是可安装commit；loaded core为C617。存在只读调用／返回与Trainer元数据／哈希observer，没有替换训练／推理函数或运行时数学。

L3仍未验收。前三配置checkpoint100／112的optimizer与scheduler已用受限NumPy数值读取器独立核验：每checkpoint分别337／337／148项状态，全部step从100到112，两类动量均变化且有限，scheduler步数与学习率一致；8项读取边界检查通过，原件SHA不变。第四配置的optimizer／scheduler负载在采证时遗漏，保留哈希不能恢复数值；需另补原112步保存阶段，本轮未提交新作业。Native `weights_only` 的protocol4 FRAME限制不证明原件损坏，也不建立Torch互操作性。不要求跨后端训练逐位一致。 L2仍未验收，原源码L4不适用；旧254028数据缓存和元数据预检失败保留，不计通过。既有CUDA L1总数127、L2/L3/L4和完整节点计数均保持不变；默认安装未认证。 [English](validation-b-cls-alignment-l1-20261211.en.md)。
