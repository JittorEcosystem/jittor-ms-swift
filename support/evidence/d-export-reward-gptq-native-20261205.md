# D 组 reward GPTQ 导出：原官方节点的独立基线与 Jittor 候选

> 2026-12-08 更新：本文下列 L2 失败属于旧产物。固定修复产物已按相同 500 对预算通过，见[新验收](d-reward-gptq-fixed-500-20261208.md)。历史失败及默认核心未合入边界保留。

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_reward_model`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

该节点分别在独立 PyTorch 和 Jittor CUDA 候选环境、各一张 NVIDIA RTX 4090 上完成原测试。两侧官方 JUnit 各为 1 通过、0 失败、0 错误、0 跳过。Jittor 候选完成 GPTQ 量化并导出实际模型权重、配置和 tokenizer 文件；原测试源码与断言未改。冻结模型权重和中英双语校准数据已核验。

两侧均使用 D 组个人修复分支中的 reward 专用 slow SentencePiece tokenizer 和 8192 token GPTQ 校准块；Jittor 侧另使用个人 Jittor 核心分支中修复 CUDA 13 CUB iterator 不兼容的 Thrust 实现。代码仍在个人分支，本文登记的是这些固定分支的原例功能结果，不表示当前 main 已包含修复。

此结果只支持该原例导出功能的限定 L1。后续冻结 500 对质量对照中，独立 PyTorch 参考准确率为 0.726，修正量化格式后的 native 与 Jittor 候选分别为 0.716 和 0.714；配对 bootstrap 准确率差下界为 -0.024，低于预定 -0.02 门槛，L2 未通过。另取一对原有排名分歧输入，在相同模型产物、加载配置与单卡环境下分别对两侧的 chosen/rejected 各重复评分三次：每侧的三次分数均相同，并与其原冻结评分一致。该窄诊断仅界定这一对输入的重复性，不解释两份导出之间的分歧，也不扩展到 500 对或改变 L2 判定。原例不涉及训练或恢复，L3 不适用。原例、当前用户要求及 D 组公开记录均无本原例性能比较或加速、省显存声明；依 CUDA 验收 v2 条件规则，L4 同步性能有理由不适用，未做性能测量且不计通过。原始 JUnit、日志、资产校验及既有失败记录保存在仓外。
