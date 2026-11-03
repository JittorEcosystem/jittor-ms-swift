# CUDA-19：缓存数据集导出与训练

通过公开 `swift export --to_cached_dataset true` 导出4条固定样本，随后公开 `swift sft --cached_dataset` 在RTX 4090上执行两步LoRA训练。导出在原生Torch环境CPU执行，训练在真实Jittor CUDA执行；没有将CPU导出当作CUDA训练通过。

- 新仓实际执行来源：`JittorEcosystem/jittor-ms-swift@f5c8e713d59e63499fdac6d5bab0bb50813a7f00`；任务脚本交付来源：`f1830388f1522c745071ac929be0a85ae1fbe1be`。
- 固定Swift：`ff5128777dd3dc5538f1a95fbcc29442c327d7d2`；实际core和compat均为`0a23c2410cf3571e15200466b4caf4019f90d8cf`，VCS和RECORD核验通过。当前集成仓77236a配方保持不变；本记录不宣称在新pin重新实测。
- 模型Qwen2-0.5B；CPython3.11、CUDA12.2.140、g++11.5、SM89。4行输入SHA256：`f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af`。
- 导出作业152669生成缓存后，首次审计错误地要求raw cache包含input_ids/labels而失败；这项比较器错误已修正。实际raw列为messages/dataset/lengths，四样本长度31/28/29/29；LazyLLMDataset向Trainer交付的真实input_ids/labels另有哈希和非空监督断言。
- 训练作业152927：COMPLETED 0:0，耗时3分46秒；真实cache分支被调用，4条样本实际tokenization，CUDA两步loss为3.8273692/2.4723678，grad_norm为86.16325/76.84506，192个LoRA参数张量变化。
- 初次FP32权重却启用默认fp16时出现非有限梯度；通过配置显式`fp16=false,bf16=false,gradient_checkpointing=false,optim=adamw_torch`，旧失败不覆盖。

脚本位于[tools/task_cached_dataset](../../tools/task_cached_dataset/)，原始JSON/日志和数据权重留在外部证据归档；精确哈希见[配置记录](../accepted-configurations.json)。功能验证只覆盖上述样本和配置，不是全模型、全精度、恢复、多卡或数值对齐声明。
