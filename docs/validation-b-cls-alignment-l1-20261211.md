# B 组分类对齐原流程 L1 验证

[证据与完整适用范围](../support/evidence/b-cls-alignment-original-l1-20261211.md) · [公开字段](../support/evidence/b-cls-alignment-original-l1-20261211.json) · [去重验收统计](validation.md#fully-accepted-unit-tests)

候选`254195.2`在一张RTX 4090完成未改动的ff512877 `tests/test_align/test_cls.py::test_llm`：1 passed、0 skipped、退出0、fallback0；Native `253452.0`直接复用。三个模型ID的四个原训练配置各112步、可训练参数汇总哈希均变化，八次原推理各200条。原函数打印准确率，没有固定准确率门槛断言。

候选为含clip-norm等产品源码修复的未发布tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa`，不是可安装commit；loaded core为C617。存在只读调用／返回与Trainer元数据／哈希observer，没有替换训练／推理函数或运行时数学。

本批仅L1从126增至127。L2未验收；L3因保存optimizer/scheduler的独立安全读取核验尚缺，保留未验收，真实更新/checkpoint证据保留，不以跨后端训练逐位一致作为L3要求。原源码L4不适用。旧254028数据缓存及元数据预检失败保留、不计通过。完整节点验收、完整接受清单和较高等级计数均不变，默认安装未认证。原始日志／模型均仓外留存。[English](validation-b-cls-alignment-l1-20261211.en.md)。
