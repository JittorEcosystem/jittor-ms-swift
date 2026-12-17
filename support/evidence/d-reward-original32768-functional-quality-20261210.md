# D 组 Reward GPTQ 原32768配置：功能通过，质量未通过

[中文](d-reward-original32768-functional-quality-20261210.md) · [English](d-reward-original32768-functional-quality-20261210.en.md)

固定 MS-Swift 4.5.2 [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py) 的 `tests/export/test_quant.py::test_reward_model`。本页更新原默认工作量的阶段证据；仅限记录的私有后端 profile，不表示当前默认安装或完整节点已验收。

| 阶段 | 实际记录 | 结果与范围 |
|---|---|---|
| 原完整导出功能 | Native `251902.0`；候选 `253822.0`，各1张 RTX4090 | 原断言各1通过/0失败/0错误/0跳过；原32768长度、256校准、batch1、seed/data_seed42、中英数据各1000条保留 |
| 原压力与保存 | 两侧各24个decoder模块、144次完整32768前向 | 各531个保存键；Q/zero/scale/g_idx各120项，候选fallback0；候选201428992个浮点值有限 |
| 新产物冻结500对L2 | Native `251948.0`复用；候选 `254034.0` | 独立真实Torch分别重载两端导出，各1000次CUDA前向、51个参数和logits在cuda:0；质量未过 |

参考准确率0.726、Native0.714、新候选0.708；适配差值-0.006，原配对bootstrap95%区间 **[-0.028,0.016]**，下界低于原-0.02门槛；margin Spearman0.9767777555。输入、500条样本顺序、chosen/rejected token哈希、全部分数有限性及新权重绑定均已独立核验。评分Step正常结束不代表L2通过；没有修改预算、样本或种子。

Native产物SHA `dffed1823d9db0c28dfcbbe29433574b14e15d693b1f861b5435a9ea5fafb7eb`；本次候选产物SHA `6e1566bfe8cbd98fbb6a7ddafe9a36c339b8e9788faa01265d2221c2760ea07a`。新候选Q/scale数组与Native仍有差异，zero/g_idx各120数组逐位同；这项存储诊断不新增质量门槛。

私有profile保留原显式InternLM2 RMSNorm forward，使用原32768压力下的SDPA及已记录FP32 mean/rsqrt兼容。核心基线`38696f73`、既有补丁SHA`6fdf2238…`，该批核心源码身份SHA `5924706398528da3d995d7efa35257ccbf017f56d7474047fd990906f38d1612`；原测试SHA和模型/导出源码SHA见[结构化摘要](d-reward-original32768-functional-quality-20261210.json)。原断言保留；这些私有修复不由此宣称已并入当前默认核心。

旧[8192块固定产物质量通过](d-reward-gptq-fixed-500-20261208.md)仅适用于旧配置；旧32GiB注意力OOM `239516.0`保留为历史。当前原32768导出功能已恢复，原32768质量仍失败，不能继续把当前状态笼统写成“默认配置仍只OOM”，也不能用8192质量替代本次质量。

本次只更新已有L1节点的工作量/证据范围，不重复增加CUDA L1/L2或完整D节点。D仍17/20适用GPU完成、3项继续，5项CPU-only不补测。L3不适用于导出原例；L4无原例性能基准或声明而不适用。日志、输入、权重、完整环境和原始回执留存仓外；本仓仅保留核对后的摘要。
