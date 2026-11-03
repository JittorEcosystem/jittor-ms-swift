# CUDA-24：公开早停训练

公开ms-swift4.5.2 SFT以Qwen2.5-1.5B-Instruct、BF16模型/FP32 LoRA运行，真实EarlyStopCallback在step3停止（上限12），保存三条评估记录。logging_steps=1；grad_norm兼容回归1 passed、6 deselected。

实际新仓来源588465d3fab166839042f7ca5d5a10d6b64b1bab，Swift ff5128777dd3dc5538f1a95fbcc29442c327d7d2；实际core为fa124604ffbca11ec2236b647d0725621d5b1298，compat为f82913e38fbf0487e64a898449a75e1021e520c4。核心修复已在个人fork cuda发布；本次不修改当前全局77236a配方。

作业153182在RTX4090、CUDA12.2.140、Python3.11上运行8:39，Slurm结果FAILED1:0。训练已完成，末尾验收器仅查一层目录，未发现trainer/v0-*/checkpoint-*/trainer_state.json；修正为递归查找后只对原产物复核，无重训。原FAILED不改报COMPLETED。

LoRA-B共196张量，其中193个非零、最大绝对值0.0009999998146668077；初始零来自实际init_weights=True与固定PEFT初始化源码，未独立捕获训练前快照，不声称全部张量更新。三次eval_loss为0.20808531、0.20510913、0.20510913，公开回调日志明确因指标稳定停止。

core1176、compat192及downstream8个带哈希RECORD条目核验通过；历史jittor_torch发行版另有8项与compat覆盖后的重叠文件不匹配，此边界保留，不称整个环境通过。

[可复用脚本](../../tools/task_early_stop/)；精确配置与外部证据SHA256见[限定配置](../accepted-configurations.json)。原始日志、逐文件记录和权重保持仓外。此结论仅覆盖上述公开功能，不声明数值对齐、性能、多卡、恢复或全库支持。
