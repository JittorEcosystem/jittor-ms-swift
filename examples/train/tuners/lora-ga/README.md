# CUDA LoRA-GA：梯度估计初始化与三步 SFT

本目录验证固定版 ms-swift 的公开 `swift sft --init_weights lora-ga` 路径。LoRA-GA 用批准的四行 Qwen2-0.5B Base JSONL 做两批梯度估计，再执行恰好三次 SFT 更新。任务隔离安装保留原算法实现，不修改梯度或分解数学。

CUDA-32 的授权配置和远端路径见 `validation-manifest.json`。Slurm 计算节点运行 `cuda32_preflight.sbatch` 完成 task-local VCS 安装、真实 CUDA tensor/JIT 与公开 Swift 参数收集；预检成功后运行 `cuda32_train_reload.sbatch`。监测到 `loraga-audit.partial.json` 的 `first_optimizer_step_completed` 后即可释放首次冷构建许可。训练脚本还会在训练退出后启动新的 Python 进程，通过公开 `swift infer` 重载 converted adapter。

探针只观测公开估计器输出、传入每个线性层的梯度、初始化因子/基权重改变量及每步训练梯度和参数更新；所有算法调用继续由固定 SHA 的 `lora_ga` 原函数执行。
