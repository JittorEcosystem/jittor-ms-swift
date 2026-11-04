# CUDA-28：DFT全参数训练限定验证

[English](CUDA-28.en.md)

在新仓实际安装提交 `ebc275bc18fab10c84df655c8c8bbb38bec73ccd`（完整准确SHA以配置登记为准）、Jittor/compat `f82913e38fbf0487e64a898449a75e1021e520c4`、Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 上，使用官方公开 `swift sft` 及 `--tuner_type full --enable_dft_loss true`。复用Qwen2-0.5B和四条本地对话，实际保存参数为BF16、batch size1、max length64、learning rate5e-5、一个epoch/四步。

四步loss均有限，分别为0.10530、0.00957、0.09106、0.09193。checkpoint中的 `model.layers.0.self_attn.q_proj.weight` 有258459个元素变化，最大绝对变化0.00015259；不声称全部参数都已逐项核验。固定logits的独立原生PyTorch与CUDA候选DFT loss最大绝对差为2.98e-8。

动态分派观察器记录为0，因此不能声称已动态捕获DFT调用。证据是本次实际保存的 `enable_dft_loss=true`、固定已安装Trainer到DFT helper的源码分派以及helper的CE×exp(-CE)独立对照。没有替换DFT数学。

训练作业153896保留原 `FAILED1:0`：四步和checkpoint完成，收尾验证器因源码字符串匹配假设退出。修正验证器后，独立作业153923 `COMPLETED0:0`，只检查已有产物，没有重训。

[精确配置及证据哈希](../../../support/accepted-configurations.json)，[简洁结果](../../../evidence/CUDA-28/result.json)。这是单卡BF16短样本功能证据，不是全仓测试、完整跨后端训练数值对齐、质量、性能、多卡或恢复结论；不外推当前全局507742d pin。

补充的真实模型集成测试复用作业`155155`保存的`checkpoint-4`，没有重新训练。测试通过Swift生产`SwiftSft` pipeline加载Qwen2模型和template并构造真实`Seq2SeqTrainer`，随后通过`compute_loss`执行一次CUDA前向。作业`155222`观察到实际DFT helper调用，logits形状为`[1, 5, 151936]`；逐token loss与`CE × exp(-CE)`公式平均绝对误差为`3.81e-7`，且与普通CE不同，Jittor fallback前后均为0。先前公开CLI的lazy-loaded callback追踪仍未捕获；本补测独立证明真实模型和trainer的回调分派。[验收回执](../../../support/evidence/CUDA-28-test-acceptance.json)，[真实模型pytest](../../../support/evidence/CUDA-28-tests/test_real_sft_dft_integration.py)。结论限于该checkpoint和固定运行配方，不外推全仓或所有模型。
