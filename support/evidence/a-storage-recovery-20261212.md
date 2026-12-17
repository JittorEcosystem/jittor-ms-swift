# A组空间恢复与短单卡复测

[机器回执](a-storage-recovery-20261212.json)。12月12日复核Home约983MiB可用、约201万空闲inode，原子写入／重命名／读回验证通过。此前257328.0的失败终态已补回服务器台账；[历史ENOSPC记录](a-space-inode-blocker-20261212.md)保留。

优先恢复`tests/train/test_cls.py::test_llm`缺失L2的观察器保真前置：同一已核SHA载荷，无模型下载，原dropout两种形状、grad/no-grad分支，基线／观察／基线的输出、梯度和RNG必须一致。该诊断不等于原例或L2通过，已过训练原例不重跑。

正常提交为**Job257893**，请求1张4090，当前PENDING／Priority，**尚无实际Step或分配卡数**。不把请求当设备证据。尝试给同一Job扩大s1/s2选择时，Slurm返回Resource temporarily unavailable，实际仍为s1；未取消、重复提交或改优先级。排队期间补齐Qwen3真实13-token首步分层入口的14项精确资产／原件与启动预检，预计新增证据低于12MiB，尚未提交该项GPU作业。

完整验收42、剩余66不变。临时缓存和计算输出沿用计算节点独占scratch，仅传回必要证据。
