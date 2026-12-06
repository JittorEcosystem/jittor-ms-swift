# D 组 BERT GPTQ 导出：原官方功能节点

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

同一冻结模型和数据在独立 PyTorch 基线与 Jittor CUDA 候选中分别运行原断言；两次官方 JUnit 均为 1 通过、0 失败、0 错误、0 跳过。Jittor 候选获单张 NVIDIA RTX 4090，完成合并及 GPTQ 导出。候选使用 D 组独立工作树和私有缓存；原测试源码与断言未改。

独立加载导出产物后，以预先冻结的 500 条 JD 留出样本比较三路任务准确率：合并模型 436/500，PyTorch GPTQ 434/500，Jittor GPTQ 443/500。Jittor 相对 PyTorch GPTQ 的额外准确率下降为 -0.018，配对重采样单侧 95% 上界为 -0.008，满足预先固定的 0.01 质量预算；Jittor 回退计数为 0，三路输入 token ID 与标签相同。这只构成该冻结留出集上的任务质量限定通过。另一个 500 条诊断集的上界为 0.014，结论仍为证据不足，不用留出集结果改写旧诊断。

两路 GPTQ 仍有 11 条预测标签不同，logits 相对 L2 距离约 0.073；不声称逐值或张量一致。同步性能 L4 在本原例范围不适用：原官方节点没有性能断言，当前用户范围仅要求适用层次，本记录也不宣称更快或更省显存；按[CUDA 适配验收 v2](../../docs/testing.md#cuda-acceptance-v2)的条件规则，不计 L4 通过。若以后提出性能要求或主张，应另做同步同规模基线与峰值显存验收。原始 JUnit、日志、逐条预测、资产哈希与已有基线证据留在仓外；其他 D 组节点分别验收。
