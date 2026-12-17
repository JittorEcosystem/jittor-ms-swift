# SDAR β5／β1：两项原例完整验收

仅登记以下两个精确node ID在记录配置下的全部适用阶段：

- `tests/train/test_sdar_loss.py::test_matches_reference_default_beta`
- `tests/train/test_sdar_loss.py::test_matches_reference_other_beta`

| 阶段 | 已有实际证据 | 验收范围 |
|---|---|---|
| L1 | 同卡双端253799.0 | 每项两端setup／call／teardown均通过，无skip／xfail，原测试源码不变 |
| L2 | 同卡双端253799.0 | 原4×6 float32输入／mask逐值无损一致，实际loss及四项指标最大差0，原atol=rtol=1e-5不变 |
| L3 | 原例源码 | 纯函数参考断言，无训练／优化器／checkpoint，不适用 |
| L4 | 同卡双端256106.0 | 原64×2048 float32 token-mean配套合约；β5／β1延迟比2.692082／2.745467，显存比0.643540，预定3倍／2倍门槛均通过 |

两阶段均为Swift ff512877、advantage源码2661cc49、候选Core20a684b；各Step实际使用1张RTX4090，独立Native与Jittor进程顺序运行，候选回退0。原L1/L2及配套L4完整记录分别见[原例返回值](a-sdar-beta-modes-return-metrics-20261210.md)和[同版本L4](a-sdar-current-paired-l4-20261211.md)。

原例的student／teacher／mask及loss在两端实际均为requires_grad=False，源码没有backward；这是无可请求梯度的原例，不人为增加额外梯度工作作为完整验收前提。性能配套中启用梯度的路径仍仅按原L4合约验收，不将其泛化为其他输入的完整梯度质量。

本次合并已通过证据，未启动新GPU作业、未重跑原例。A组完整CUDA节点从36增至38，未完成适用GPU范围从72减至70；已收集141、待收集5以及既有L1–L4等级计数不变，不重复加计阶段。

仅认证固定输入桥接及记录的公共Core20a覆盖配置，**不认证默认依赖安装或全库支持**。不扩展到其他SDAR节点，不把256155.0诊断或旧seq-sum范数失败计为通过；旧优化源码L4也继续分开保留。

[机器可读逐节点验收与原件校验值](a-sdar-beta5-beta1-complete-20261211.json)。原始报告、日志和模型／缓存留在仓外。
