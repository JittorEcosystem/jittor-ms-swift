# CUDA-28：DFT全参数训练限定验证

[English](CUDA-28.en.md)

在新仓实际安装提交 `ebc275bc18fab10c84df655c8c8bbb38bec73ccd`（完整准确SHA以配置登记为准）、Jittor/compat `f82913e38fbf0487e64a898449a75e1021e520c4`、Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 上，使用官方公开 `swift sft` 及 `--tuner_type full --enable_dft_loss true`。复用Qwen2-0.5B和四条本地对话，实际保存参数为BF16、batch size1、max length64、learning rate5e-5、一个epoch/四步。

四步loss均有限，分别为0.10530、0.00957、0.09106、0.09193。checkpoint中的 `model.layers.0.self_attn.q_proj.weight` 有258459个元素变化，最大绝对变化0.00015259；不声称全部参数都已逐项核验。固定logits的独立原生PyTorch与CUDA候选DFT loss最大绝对差为2.98e-8。

动态分派观察器记录为0，因此不能声称已动态捕获DFT调用。证据是本次实际保存的 `enable_dft_loss=true`、固定已安装Trainer到DFT helper的源码分派以及helper的CE×exp(-CE)独立对照。没有替换DFT数学。

训练作业153896保留原 `FAILED1:0`：四步和checkpoint完成，收尾验证器因源码字符串匹配假设退出。修正验证器后，独立作业153923 `COMPLETED0:0`，只检查已有产物，没有重训。

[精确配置及证据哈希](../../../support/accepted-configurations.json)，[简洁结果](../../../evidence/CUDA-28/result.json)。这是单卡BF16短样本功能证据，不是全仓测试、完整跨后端训练数值对齐、质量、性能、多卡或恢复结论；不外推当前全局507742d pin。

真实生产路径的数值验收复用作业`155155`的`checkpoint-4`。作业`155418`通过Swift生产`SwiftSft`、Qwen2、Template和`Seq2SeqTrainer`执行CUDA前向，观察器只记录DFT开关，不在helper内部同步读取张量；计算完成后再取logits和loss。原始独立FP64门槛`rtol=1e-5, atol=1e-6`通过，最大绝对误差为`3.4625e-7`。此前作业`155320`的失败来自在helper内部调用CPU/NumPy快照，强制Jittor惰性图提前物化并改变执行路径，因此只保留为观察器诊断，不作为生产路径验收结果。相同输入的原生PyTorch比较显示，接近确定类别的token上两种后端FP32结果相差`4.0546e-6`；原生PyTorch FP32自身相对FP64也差`4.2928e-6`，而Jittor生产结果相对FP64差`2.3826e-7`。不放宽原门槛、不采纳新的误差界、不修改核心数值公式或全局pin。详见[数值审计](../../../support/evidence/CUDA-28-real-dft-numeric-audit.json)、[验收回执](../../../support/evidence/CUDA-28-test-acceptance.json)、[无同步生产路径测试](../../../support/evidence/CUDA-28-tests/test_real_sft_dft_production_path.py)和[Slurm原生PyTorch对照收据](../../../support/evidence/CUDA-28-native-torch-reference-155432.json)。这是单checkpoint单前向证据，不代表全仓或所有模型覆盖。
