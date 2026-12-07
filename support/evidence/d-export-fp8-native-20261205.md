# D 组 FP8 导出：独立原例与 Jittor CUDA 候选

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)。范围仅为原官方节点 [`tests/export/test_quant.py::test_fp8`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。

独立 PyTorch 基线与 Jittor CUDA 候选分别在单张 NVIDIA RTX 4090 上按原断言运行，官方 JUnit 均为 1 通过、0 失败、0 错误、0 跳过。两次运行都涵盖 FP8 导出、模型加载及交互式推理；模型资产在运行前完成校验。原测试源码与断言未改；运行器为交互输入提供固定的 `Hello` 与 `exit`。这一条固定输入的可见回复文本相同。

功能 L1 仍只按两条独立官方原例及其原断言登记。另以预先冻结的 512 条 Alpaca zh 输出和 63,484 个输出 token 做三路数值 L2：base、独立 PyTorch FP8、Jittor FP8 的 PPL 分别为 5.209383、5.240954、5.225380；三路语料及 token 身份一致。Jittor 相对独立 FP8 的 PPL 变化为 -0.2972%，2000 次配对抽样的 95% 区间为 [-0.4229%, -0.1756%]，其上界低于 2% 预算，限定 L2 通过。原例及当前任务均无本原例性能比较或加速、省显存声明；L4 不适用且未计通过。原始 JUnit、评分、日志、资产核验及哈希留在仓外；既有失败记录保留。

冻结导出的模型配置、生成配置、分词器配置和特殊 token 映射在两侧相同；导出参数文件只在模型与输出目录的侧别路径上不同。两份 safetensors 均有 686 个同名、同形状、同 dtype 的张量，数据总长度相同。文件头长度和张量储存顺序不同，因此文件级哈希不同不能单独证明张量值不同。按各文件自己的偏移完整读取核对，686 个张量的元数据与值均相同。

上述静态比较单独不构成 L2；L2 的通过依据为正式冻结评分和配对比较。作业时长仅用于调度；不声明完整进程 GPU 显存峰值或 L4 性能结果。
