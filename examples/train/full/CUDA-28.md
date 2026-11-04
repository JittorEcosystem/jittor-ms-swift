# CUDA-28：DFT全参数训练限定验证

[English](CUDA-28.en.md)

在新仓实际安装提交 `ebc275bc18fab10c84df655c8c8bbb38bec73ccd`（完整准确SHA以配置登记为准）、Jittor/compat `f82913e38fbf0487e64a898449a75e1021e520c4`、Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 上，使用官方公开 `swift sft` 及 `--tuner_type full --enable_dft_loss true`。复用Qwen2-0.5B和四条本地对话，实际保存参数为BF16、batch size1、max length64、learning rate5e-5、一个epoch/四步。

四步loss均有限，分别为0.10530、0.00957、0.09106、0.09193。checkpoint中的 `model.layers.0.self_attn.q_proj.weight` 有258459个元素变化，最大绝对变化0.00015259；不声称全部参数都已逐项核验。固定logits的独立原生PyTorch与CUDA候选DFT loss最大绝对差为2.98e-8。

动态分派观察器记录为0，因此不能声称已动态捕获DFT调用。证据是本次实际保存的 `enable_dft_loss=true`、固定已安装Trainer到DFT helper的源码分派以及helper的CE×exp(-CE)独立对照。没有替换DFT数学。

训练作业153896保留原 `FAILED1:0`：四步和checkpoint完成，收尾验证器因源码字符串匹配假设退出。修正验证器后，独立作业153923 `COMPLETED0:0`，只检查已有产物，没有重训。

[精确配置及证据哈希](../../../support/accepted-configurations.json)，[简洁结果](../../../evidence/CUDA-28/result.json)。这是单卡BF16短样本功能证据，不是全仓测试、完整跨后端训练数值对齐、质量、性能、多卡或恢复结论；不外推当前全局507742d pin。
