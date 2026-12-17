# Reward 原32768配置 CUDA 验证

独立Native251902.0与候选253822.0各单RTX4090完成原完整导出，限记录的私有profile。原32768/256压力、24层、144次全长前向、531保存键及四组各120量化数组核验通过，候选fallback0。

新产物冻结500对254034.0质量仍未达原预算：Native0.714/候选0.708，配对95%区间[-0.028,0.016]下界低于-0.02；两端导出由独立真实Torch重载评分。旧8192块质量结果另列，不新增完整节点、默认安装或性能声明。

[已核对证据](../support/evidence/d-reward-original32768-functional-quality-20261210.md) · [结构化摘要](../support/evidence/d-reward-original32768-functional-quality-20261210.json)
