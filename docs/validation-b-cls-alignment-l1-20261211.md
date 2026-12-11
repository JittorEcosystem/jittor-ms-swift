# B 组分类对齐原流程 L1 与适用训练 L3

完整原例L1复用Native253452.0与候选254195.2。前三配置保存状态复用；第四配置255394.2完成原112步、完整checkpoint100/112和两组各200条原推理。337/337/148/336项状态全部100→112，两类动量有限变化，所有可训练参数初末变化，保存参数与现场最终值相符。

仅原训练/保存/checkpoint推理范围的L3通过；一个BF16 bias尾段未变如实记录，原例无逐张量每区间变化断言。L2、续训、RNG恢复、Torch互操作和默认安装未认证；源码为未发布3305/C617。只增L3一项，不重计已有L1或完整节点。详见[完整证据](../support/evidence/b-cls-alignment-original-l1-20261211.md)与[机器回执](../support/evidence/b-cls-alignment-original-l1-20261211.json)。[English](validation-b-cls-alignment-l1-20261211.en.md)。
