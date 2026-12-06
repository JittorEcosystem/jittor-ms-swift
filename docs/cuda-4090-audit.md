# RTX 4090 逐脚本适配盘点

[中文](cuda-4090-audit.md) · [English](cuda-4090-audit.en.md)

[返回支持表](support.md)

**152 个任务，458 个脚本和 Notebook。** 固定 Swift 版本，单任务最多 8 张 RTX 4090。逐项列出可提取的模型、命令参数和引用配置。脚本未写出的选项仍遵循运行时默认值。可尝试适配的脚本仍需 CUDA 冒烟和峰值实测。

重建清单时，先用 `python tools/cuda_resource_audit.py --capture /path/to/pinned-ms-swift` 读取固定上游，然后运行 `python tools/support_matrix.py --update` 生成中英文页面。

| 适配判断 | 脚本数 |
|---|---:|
| 资源不足 | 47 |
| 原并行配置需调整 | 10 |
| 多机待确认 | 5 |
| 可尝试适配 | 101 |
| 需显存预检 | 202 |
| 按模型或输入确认 | 40 |
| 客户端或上游服务输入 | 16 |
| 上游已弃用入口 | 1 |
| 辅助入口 | 11 |
| 无需 CUDA 资源 | 2 |
| 其他设备原例 | 23 |

## LoRA 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/train/qwen3/qwen3_lora_deepspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3/qwen3_lora_deepspeed.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-32B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero3`, `nproc_per_node=8`, `NPROC_PER_NODE=$nproc_per_node` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3/qwen3_lora_fsdp/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3/qwen3_lora_fsdp/train.sh) | `accelerate launch`, `model=Qwen/Qwen3-32B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=10`, `gradient_accumulation_steps=2`, `gradient_checkpointing=true`, `max_length=1200`, `attn_impl=flash_attention_2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_5_lora_fsdp2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_5_lora_fsdp2.sh) | `accelerate launch`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=2`, `gradient_checkpointing=true`, `max_length=2048`, `attn_impl=flash_attention_2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`train/lora_sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/lora_sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 全参数微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/infer.sh) | `swift infer`, `model=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`qwen2_5_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/qwen2_5_32b.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-32B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=8192`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **原并行配置需调整**. Qwen2.5-7B-Instruct BF16 全参，原单卡即使只计权重和 BF16 梯度也超过 24 GiB。需改为多卡分片后预检。 |

## 量化 LoRA 微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`awq/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/awq/merge_lora.sh) | `swift export`, `model=Qwen/Qwen2.5-7B-Instruct`, `adapters=output/vx-xxx/checkpoint-xxx` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`awq/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/awq/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct-AWQ`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`bnb/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/bnb/merge_lora.sh) | `swift export`, `adapters=output/vx-xxx/checkpoint-xxx` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`bnb/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/bnb/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `quant_method=bnb`, `quant_bits=4`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/gptq.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-72B-Instruct-GPTQ-Int4`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`hqq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/hqq.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `quant_method=hqq`, `quant_bits=4`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`train/tuners/qlora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/qlora/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `quant_bits=4`, `quant_method=bnb`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |

## GRPO 强化学习

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/grpo/fsdp2/qwen3_5_4b_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/grpo/fsdp2/qwen3_5_4b_lora.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-4B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.20`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=1024`, `max_length=256`, `max_completion_length=128`, `tuner_type=lora`, `lora_rank=8`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `gradient_checkpointing=false`, `fsdp=fsdp2`, `NPROC_PER_NODE=2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_5_lora_grpo_fsdp2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_fsdp2.sh) | `accelerate launch`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-35B-A3B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=4`, `vllm_max_model_len=4096`, `tuner_type=lora`, `torch_dtype=bfloat16`, `max_length=1024`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `offload_model=true`, `offload_optimizer=true`, `gradient_checkpointing=false`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`external/agent.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/agent.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=server`, `torch_dtype=bfloat16`, `max_length=2048`, `per_device_train_batch_size=7`, `max_completion_length=1024`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6`, `NPROC_PER_NODE=7` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`external/grpo_32b_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_32b_full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-32B-Instruct`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **资源不足**. Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`external/grpo_7b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_7b.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=2`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, `NPROC_PER_NODE=6` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`external/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_length=12000`, `max_completion_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3_offload`, `CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7`, `NPROC_PER_NODE=7` | **原并行配置需调整**. Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。外置 rollout 示例单卡加载。训练卡与推理卡必须重新分配。 |
| [`external/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_lora.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=lora`, `torch_dtype=bfloat16`, `max_length=12000`, `max_completion_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7`, `NPROC_PER_NODE=7` | **原并行配置需调整**. Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。外置 rollout 示例单卡加载。训练卡与推理卡必须重新分配。 |
| [`external/vllm_gym.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/vllm_gym.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-3B-Instruct`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=server`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, `NPROC_PER_NODE=6` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`external/vllm_multi_turn.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/vllm_multi_turn.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-1.7B`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=server`, `torch_dtype=bfloat16`, `max_completion_length=8192`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=1,2`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`internal/full_lmdeploy.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/full_lmdeploy.sh) | — | **上游已弃用入口**. 固定版本的脚本仅包含弃用说明，没有可执行训练命令。 |
| [`internal/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=2`, `vllm_max_model_len=16384`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_length=12000`, `max_completion_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3_offload`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **原并行配置需调整**. Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。原 colocate rollout 为 TP=2，每卡仅权重约 28 GiB。提高 TP 后还需重算引擎预算。 |
| [`internal/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_lora.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=2`, `vllm_max_model_len=16384`, `tuner_type=lora`, `torch_dtype=bfloat16`, `max_length=12000`, `max_completion_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3`, `offload_model=true`, `offload_optimizer=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **原并行配置需调整**. Qwen3-30B-A3B 的未量化 BF16 rollout 权重约 56 GiB。原 colocate rollout 为 TP=2，每卡仅权重约 28 GiB。提高 TP 后还需重算引擎预算。 |
| [`internal/qlora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/qlora.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-3B-Instruct`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=10240`, `tuner_type=lora`, `quant_method=bnb`, `quant_bits=4`, `torch_dtype=bfloat16`, `max_length=2048`, `max_completion_length=8192`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`internal/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/transformers.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B`, `tuner_type=lora`, `lora_rank=8`, `torch_dtype=bfloat16`, `max_completion_length=1024`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`internal/vllm_72b_4gpu.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_72b_4gpu.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-72B-Instruct`, `tuner_type=lora`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.55`, `vllm_max_model_len=2048`, `vllm_tensor_parallel_size=4`, `torch_dtype=bfloat16`, `max_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_completion_length=1024`, `deepspeed=zero3_offload`, `offload_optimizer=true`, `offload_model=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **原并行配置需调整**. 原 vLLM TP=4，完整 BF16 权重约 134 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 55%，需增大 TP 并重算预算。 |
| [`internal/vllm_lora_qwenvl72b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_lora_qwenvl72b.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-72B-Instruct`, `tuner_type=lora`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=8192`, `vllm_tensor_parallel_size=4`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `max_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_completion_length=2048`, `deepspeed=zero3`, `offload_optimizer=true`, `offload_model=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **原并行配置需调整**. 原 vLLM TP=4，完整 BF16 权重约 134 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 50%，需增大 TP 并重算预算。 |
| [`internal/vllm_multi_turn.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_multi_turn.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-3B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=2048`, `vllm_tensor_parallel_size=4`, `max_length=2048`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_completion_length=2048`, `deepspeed=zero3`, `offload_optimizer=true`, `offload_model=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`internal/vllm_vl7b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_vl7b.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=4`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_completion_length=1024`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`multi_node/Qwen2_5_32B_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/Qwen2_5_32B_full.sh) | `swift rollout`, `swift rlhf`, `deepspeed`, `model=Qwen/Qwen2.5-32B-Instruct`, `vllm_tensor_parallel_size=2`, `rlhf_type=grpo`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=0,1/0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **资源不足**. Qwen2.5-32B BF16 全参 + ZeRO-3，无卸载。按 Adam 的 FP32 一阶、二阶矩计算，仅优化器矩就约 238 GiB，超过 8 卡总显存。 |
| [`multi_node/colocate_multi_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node1.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-Math-7B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=4096`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=4096`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=2`, `NPROC_PER_NODE=4` | **资源不足**. Qwen2.5-Math-7B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`multi_node/colocate_multi_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node2.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-Math-7B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=4096`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=4096`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=2`, `NPROC_PER_NODE=4` | **资源不足**. Qwen2.5-Math-7B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`multi_node/server_multi_node.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/server_multi_node.sh) | `swift rollout`, `swift rlhf`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `vllm_tensor_parallel_size=2`, `vllm_data_parallel_size=2`, `rlhf_type=grpo`, `use_vllm=true`, `vllm_mode=server`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=2`, `NPROC_PER_NODE=4` | **多机待确认**. 原部署包含两个 rollout 节点和两个训练节点，共 16 卡。需确认能否在 8 卡内重新分配两类进程并保留多机通信。 |
| [`multi_node/train_dlc.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/train_dlc.sh) | `torchrun`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_length=2048`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_max_model_len=2048`, `vllm_gpu_memory_utilization=0.3`, `vllm_tensor_parallel_size=4`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_completion_length=2048`, `deepspeed=zero3_offload`, `NNODES=$WORLD_SIZE`, `nproc_per_node=8`, `nnodes=${WORLD_SIZE}`, `node_rank=${RANK}` | **多机待确认**. 原多机布局每节点 8 卡。需确认 DLC 能否按更少的每节点卡数联合分配，且 rollout 张量并行仍为 4。 |
| [`opd_rl.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/opd_rl.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-9B`, `tuner_type=lora`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=4096`, `torch_dtype=bfloat16`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=2`, `max_length=2048`, `max_completion_length=2048`, `deepspeed=zero2`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/deepeyes/deepeyes.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/deepeyes/deepeyes.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `use_vllm=true`, `vllm_mode=server`, `offload_optimizer=true`, `offload_model=true`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `deepspeed=zero3`, `gradient_accumulation_steps=4`, `CUDA_VISIBLE_DEVICES=0,1,2`, `NPROC_PER_NODE=3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/deepeyes/deepeyes_plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/deepeyes/deepeyes_plugin.py) | `swift deploy` | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`plugin/gsm8k/gsm8k.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/gsm8k/gsm8k.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=10240`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_length=2048`, `max_completion_length=8192`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/gsm8k/gsm8k_plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/gsm8k/gsm8k_plugin.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`plugin/openenv/run_grpo_sudoku.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/openenv/run_grpo_sudoku.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-4B`, `torch_dtype=bfloat16`, `max_completion_length=256`, `max_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_max_model_len=12288`, `vllm_gpu_memory_utilization=0.35`, `gradient_checkpointing=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/openenv/run_grpo_sudoku_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/openenv/run_grpo_sudoku_server.sh) | `swift rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-4B`, `torch_dtype=bfloat16`, `max_completion_length=256`, `max_length=8192`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `use_vllm=true`, `vllm_mode=server`, `gradient_checkpointing=true`, `CUDA_VISIBLE_DEVICES=1,2,3`, `NPROC_PER_NODE=3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/openenv/start_sudoku_server.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/openenv/start_sudoku_server.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`plugin/openenv/sudoku_scheduler.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/openenv/sudoku_scheduler.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`plugin/plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/plugin.py) | `TransformersEngine`, `swift deploy`, `swift rlhf`, `swift rollout`, `model=Qwen/Qwen2.5-7B-Instruct/<model_name>`, `infer_backend=vllm/vllm'.")`, `rlhf_type=grpo` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/run_external_reward_func.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/run_external_reward_func.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=16384`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=8192`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `offload_model=true`, `offload_optimizer=true`, `deepspeed=zero1`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/run_external_reward_model.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/run_external_reward_model.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `reward_model=Qwen/Qwen2.5-3B-Instruct`, `offload_model=true`, `offload_optimizer=true`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/run_external_scheduler.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/run_external_scheduler.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `use_vllm=true`, `vllm_mode=server`, `max_completion_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=1,2,3`, `NPROC_PER_NODE=3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/treepo/tree_rollout.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/treepo/tree_rollout.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`plugin/treepo/tree_rollout.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/treepo/tree_rollout.sh) | `swift rollout`, `swift rlhf`, `model=Qwen/Qwen2.5-0.5B`, `rlhf_type=grpo`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `CUDA_VISIBLE_DEVICES=0/1` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`plugin/treepo/tree_rollout_plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/plugin/treepo/tree_rollout_plugin.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`qwen2_5_omni/grpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/qwen2_5_omni/grpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-Omni-7B`, `tuner_type=lora`, `lora_rank=8`, `torch_dtype=bfloat16`, `max_completion_length=2048`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`qwen2_5_omni/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/qwen2_5_omni/infer.sh) | `swift infer`, `adapters=vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`train/on_policy_distillation.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/on_policy_distillation.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen3-8B-Base`, `teacher_model=Qwen/Qwen3-32B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_length=16000`, `max_completion_length=8192`, `deepspeed=zero2`, `teacher_deepspeed=zero3`, `attn_impl=flash_attn`, `use_vllm=true`, `vllm_mode=server`, `NPROC_PER_NODE=7`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6` | **资源不足**. Qwen3-8B-Base BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 26.1 GiB，还未计梯度。 |

## DPO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo/full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo/lora.sh) | `swift rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 奖励模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm/infer.py) | `TransformersEngine`, `model_literal=Qwen/Qwen2.5-7B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm/train.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=rm`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## PPO 强化学习

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=ppo`, `model=LLM-Research/Meta-Llama-3.1-8B-Instruct`, `reward_model=AI-ModelScope/Skywork-Reward-Llama-3.1-8B-v0.2`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=2048`, `deepspeed=zero3`, `nproc_per_node=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=$nproc_per_node` | **资源不足**. Swift 同时训练 8B 策略和由奖励 checkpoint 初始化的 8B 价值模型。两者的 BF16 权重、梯度、FP32 主权重及 Adam 矩保守估算已约 238 GiB，尚未计冻结的参考模型和奖励模型。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/lora.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=ppo`, `model=LLM-Research/Meta-Llama-3.1-8B-Instruct`, `reward_model=AI-ModelScope/Skywork-Reward-Llama-3.1-8B-v0.2`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## GKD 知识蒸馏

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`fast.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/fast.sh) | `swift infer`, `swift rlhf`, `deepspeed`, `model=$teacher_model/Qwen/Qwen2.5-7B/Qwen/Qwen2.5-14B-Instruct`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `rlhf_type=gkd`, `teacher_model=$teacher_model/Qwen/Qwen2.5-14B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=4096`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=Qwen/Qwen2.5-7B`, `teacher_model=Qwen/Qwen2.5-14B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=2048`, `max_completion_length=512`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`multi_turn.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/multi_turn.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-9B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=4096`, `max_completion_length=2048`, `deepspeed=zero3`, `attn_impl=flash_attn`, `teacher_deepspeed=zero3_offload`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.3`, `vllm_max_model_len=8192`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`teacher_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/teacher_server.sh) | `swift rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3.5-4B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=$max_total_length`, `torch_dtype=bfloat16`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `max_length=$max_prompt_length`, `max_completion_length=$max_completion_length`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`think_model.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/think_model.sh) | `swift infer`, `swift rlhf`, `deepspeed`, `model=$teacher_model/Qwen/Qwen3-8B-Base/Qwen/Qwen3-8B`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `rlhf_type=gkd`, `teacher_model=$teacher_model/Qwen/Qwen3-8B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_length=4096`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`vllm_colocate.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/vllm_colocate.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=Qwen/Qwen2.5-7B`, `teacher_model=Qwen/Qwen2.5-14B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=2048`, `max_completion_length=512`, `deepspeed=zero3`, `attn_impl=flash_attn`, `teacher_deepspeed=zero3_offload`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.3`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`vllm_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/vllm_server.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=Qwen/Qwen2.5-7B`, `teacher_model=Qwen/Qwen2.5-14B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=2048`, `max_completion_length=512`, `deepspeed=zero3`, `attn_impl=flash_attn`, `use_vllm=true`, `vllm_mode=server`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 语言模型推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`cli_demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/cli_demo.sh) | `swift infer`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=transformers`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`demo.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo.py) | `TransformersEngine`, `VllmEngine`, `SglangEngine`, `LmdeployEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-1.5B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`demo_hf.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_hf.py) | `TransformersEngine`, `model_literal=Qwen/Qwen2.5-7B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`demo_lora.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_lora.py) | `TransformersEngine`, `VllmEngine`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`train/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## vLLM 推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/infer/vllm/dp_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/infer/vllm/dp_tp.sh) | `swift infer`, `model=Qwen/Qwen3-8B`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `vllm_tensor_parallel_size=2`, `max_new_tokens=2048`, `NPROC_PER_NODE=4` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`dp_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/dp_tp.sh) | `swift infer`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `vllm_tensor_parallel_size=2`, `max_new_tokens=2048`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mllm_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_ddp.sh) | `swift infer`, `model=Qwen/Qwen2.5-Omni-7B`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_tp.sh) | `swift infer`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_tensor_parallel_size=2`, `vllm_max_model_len=32768`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mtp.sh) | `swift infer`, `model=Qwen/Qwen3-Next-80B-A3B-Instruct`, `vllm_tensor_parallel_size=4`, `infer_backend=vllm`, `vllm_max_model_len=8192`, `vllm_gpu_memory_utilization=0.9`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **原并行配置需调整**. 原 vLLM TP=4，完整 BF16 权重约 149 GiB，分到每卡仍超过 24 GiB。原引擎预算为单卡显存的 90%，需增大 TP 并重算预算。 |

## 模型服务部署

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/deploy/vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/deploy/vllm.sh) | `swift deploy`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=vllm` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`client/llm/base/openai_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/llm/base/openai_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-1.5B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client/llm/base/swift_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/llm/base/swift_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-1.5B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client/llm/chat/openai_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/llm/chat/openai_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen3.5-4B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client/llm/chat/swift_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/llm/chat/swift_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen3.5-4B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client/mllm/openai_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/mllm/openai_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-VL-3B-Instruct` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client/mllm/swift_client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/client/mllm/swift_client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-VL-3B-Instruct` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`sglang.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/sglang.sh) | `swift deploy`, `model=Qwen/Qwen3-8B`, `infer_backend=sglang`, `max_new_tokens=2048`, `sglang_context_length=8192`, `sglang_tp_size=2`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/vllm.sh) | `swift deploy`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`vllm_dp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/vllm_dp.sh) | `swift deploy`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `infer_backend=vllm`, `vllm_max_model_len=8192`, `vllm_gpu_memory_utilization=0.9`, `vllm_data_parallel_size=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## LoRA 权重合并

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`export/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) | `swift export`, `adapters=output/vx-xxx/checkpoint-xxx` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## 语言模型评估

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`sglang.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/sglang.sh) | `swift eval`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=sglang`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/vllm.sh) | `swift eval`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 持续预训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain/train.sh) | `swift pt`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `deepspeed=zero3`, `max_length=8192`, `attn_impl=flash_attn`, `nproc_per_node=4`, `NPROC_PER_NODE=$nproc_per_node`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 多模态联合微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`lora_llm_full_vit/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/lora_llm_full_vit/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`lora_llm_full_vit/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/lora_llm_full_vit/merge_lora.sh) | `swift export`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`lora_llm_full_vit/seq_cls.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/lora_llm_full_vit/seq_cls.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora_llm`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `lora_rank=16`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora_llm_full_vit/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/lora_llm_full_vit/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora_llm`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=16`, `gradient_accumulation_steps=4`, `max_length=8192`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`omni/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/omni/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`omni/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/omni/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-Omni-7B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`vit_gradient_checkpointing.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/vit_gradient_checkpointing.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `freeze_vit=false`, `gradient_accumulation_steps=1`, `gradient_checkpointing=true`, `max_length=2048`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 基础模型对话微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat/full.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-1.5B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat/lora.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-1.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`lora2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat/lora2.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-1.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Transformers 推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`batch_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/batch_ddp.sh) | `swift infer`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=transformers`, `max_new_tokens=512`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`bert.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/bert.sh) | `swift infer`, `adapters=swift/test_bert`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/lora.sh) | `swift infer`, `adapters=swift/test_lora`, `infer_backend=transformers`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`mllm_device_map.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/mllm_device_map.sh) | `swift infer`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `infer_backend=transformers`, `max_new_tokens=512`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`prm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/prm.sh) | `swift infer`, `model=Qwen/Qwen2.5-Math-PRM-7B`, `infer_backend=transformers`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`reward_model.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/reward_model.sh) | `swift infer`, `model=Shanghai_AI_Laboratory/internlm2-1_8b-reward`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## SGLang 推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/demo.sh) | `swift infer`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=sglang`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`distill_qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/distill_qwen3_235b.sh) | `swift infer`, `model=Qwen/Qwen3-235B-A22B-Instruct-2507`, `infer_backend=sglang`, `sglang_context_length=12000`, `sglang_tp_size=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |
| [`mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/mtp.sh) | `swift infer`, `model=ZhipuAI/GLM-4.5-Air`, `sglang_tp_size=4`, `infer_backend=sglang`, `sglang_context_length=8192`, `max_new_tokens=2048`, `sglang_mem_fraction_static=0.7`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) 为 106B。原 SGLang MTP 命令未量化或卸载，BF16 权重约 197.4 GiB，超出八卡总显存。 |
| [`tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/tp.sh) | `swift infer`, `model=Qwen/Qwen3-8B`, `infer_backend=sglang`, `max_new_tokens=2048`, `sglang_context_length=8192`, `sglang_tp_size=2`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## LMDeploy 推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`batch_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/batch_ddp.sh) | `swift infer`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `infer_backend=lmdeploy`, `max_new_tokens=512`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/mllm_tp.sh) | `swift infer`, `model=OpenGVLab/InternVL2_5-1B`, `infer_backend=lmdeploy`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## LoRA 服务部署

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/client.py) | — | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/server.sh) | `swift deploy`, `adapters=lora1=swift/test_lora`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## 交互式应用

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`base_url/demo.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app/base_url/demo.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-1.5B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`base_url/demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app/base_url/demo.sh) | `swift app`, `model=<model_name>`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`llm/sglang.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app/llm/sglang.sh) | `swift app`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=sglang`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`llm/vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app/llm/vllm.sh) | `swift app`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=vllm`, `max_new_tokens=2048`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app/mllm.sh) | `swift app`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 模型量化导出

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`awq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/awq.sh) | `swift export`, `model=Qwen/Qwen2.5-72B-Instruct`, `device_map=cpu`, `max_length=2048`, `quant_method=awq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`bert/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/bnb.sh) | `swift export`, `swift infer`, `adapters=swift/test_bert`, `model=output/swift_test_bert_merged/output/swift_test_bert_bnb_int4`, `quant_bits=4`, `quant_method=bnb`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`bert/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/gptq.sh) | `swift export`, `swift infer`, `adapters=swift/test_bert`, `model=output/swift_test_bert_merged/output/swift_test_bert_gptq_int4`, `quant_bits=4`, `quant_method=gptq`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bnb.sh) | `swift export`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `quant_method=bnb`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/fp8.sh) | `swift export`, `model=Qwen/Qwen2.5-3B-Instruct`, `quant_method=fp8`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq.sh) | `swift export`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `max_length=2048`, `quant_method=gptq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`gptq_v2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq_v2.sh) | `swift export`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `max_length=2048`, `quant_method=gptq_v2`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`mllm/awq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/awq.sh) | `swift export`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `max_length=2048`, `quant_method=awq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`mllm/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/bnb.sh) | `swift export`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `quant_method=bnb`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`mllm/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/fp8.sh) | `swift export`, `model=Qwen/Qwen3.5-4B`, `quant_method=fp8`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`mllm/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/gptq.sh) | `swift export`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `max_length=2048`, `quant_method=gptq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`moe/awq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/awq.sh) | `swift export`, `model=Qwen/Qwen3-30B-A3B`, `device_map=auto`, `max_length=8192`, `quant_method=awq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`moe/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/bnb.sh) | `swift export`, `model=Qwen/Qwen3-30B-A3B`, `quant_method=bnb`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`moe/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/fp8.sh) | `swift export`, `model=Qwen/Qwen3-30B-A3B`, `quant_method=fp8`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`moe/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/gptq.sh) | `swift export`, `model=Qwen/Qwen2-57B-A14B-Instruct`, `max_length=4096`, `quant_method=gptq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`omni/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/omni/gptq.sh) | `swift export`, `model=Qwen/Qwen2.5-Omni-7B`, `max_length=2048`, `quant_method=gptq`, `quant_bits=4`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`reward_model/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/bnb.sh) | `swift export`, `swift infer`, `model=Shanghai_AI_Laboratory/internlm2-1_8b-reward/output/internlm2-1_8b-reward-bnb-int4`, `quant_bits=4`, `quant_method=bnb`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`reward_model/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/gptq.sh) | `swift export`, `swift infer`, `model=Shanghai_AI_Laboratory/internlm2-1_8b-reward/output/internlm2-1_8b-reward-gptq-int4`, `quant_bits=4`, `max_length=2048`, `quant_method=gptq`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |

## OPSD 在线策略蒸馏

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`opsd.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd/opsd.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=Qwen/Qwen3-4B`, `teacher_model=Qwen/Qwen3-4B`, `tuner_type=lora`, `lora_rank=64`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.7`, `vllm_max_model_len=10240`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `max_length=8192`, `max_completion_length=2048`, `gradient_checkpointing=true`, `deepspeed=zero0`, `attn_impl=flash_attn`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`opsd_plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd/opsd_plugin.py) | `swift rlhf`, `rlhf_type=gkd/grpo`, `teacher_model=<same-as-model>` | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |

## CPO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/rlhf/cpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=cpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## KTO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/rlhf/kto.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=kto`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## MPO 混合偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/rlhf/mpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `freeze_vit=true`, `deepspeed=zero3`, `max_length=4096`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## ORPO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/rlhf/orpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=orpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## SIMPO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/rlhf/simpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=simpo`, `model=Qwen/Qwen2.5-3B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 训练与评估联动

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-0.5B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 在线服务评估

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`demo.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url/demo.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-0.5B-Instruct` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url/eval.sh) | `swift eval`, `model=<model_name>` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |

## 视觉语言模型评估

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) | `swift eval`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 多模态 DPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo/full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `freeze_vit=true`, `deepspeed=zero3`, `max_length=4096`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo/lora.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `deepspeed=zero2`, `max_length=4096`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 多模态 GKD 蒸馏

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`fast.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd/fast.sh) | `swift infer`, `swift rlhf`, `deepspeed`, `model=$teacher_model/OpenGVLab/InternVL3-2B-Pretrained/OpenGVLab/InternVL3-8B`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `rlhf_type=gkd`, `teacher_model=$teacher_model/OpenGVLab/InternVL3-8B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `max_length=4096`, `deepspeed=zero2`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd/full.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=gkd`, `model=OpenGVLab/InternVL3-2B-Pretrained`, `teacher_model=OpenGVLab/InternVL3-8B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `deepspeed=zero2`, `attn_impl=flash_attn`, `max_length=4096`, `max_completion_length=512`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 向量嵌入模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`qwen3/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding/qwen3/infer.py) | `TransformersEngine`, `model_literal=Qwen/Qwen3-Embedding-4B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen3/qwen3_emb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding/qwen3/qwen3_emb.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Embedding-4B`, `tuner_type=lora`, `lora_rank=8`, `attn_impl=flash_attn`, `torch_dtype=bfloat16`, `max_length=8192`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=1`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`qwen3/qwen3_vl_emb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding/qwen3/qwen3_vl_emb.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-VL-Embedding-8B`, `tuner_type=lora`, `lora_rank=8`, `attn_impl=flash_attn`, `torch_dtype=bfloat16`, `max_length=8192`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=1`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`train_gme.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding/train_gme.sh) | `swift sft`, `deepspeed`, `model=iic/gme-Qwen2-VL-2B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=2`, `deepspeed=zero3`, `nproc_per_node=8`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 重排序模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`qwen3/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/qwen3/infer.py) | `TransformersEngine`, `model_literal=Qwen/Qwen3-Reranker-4B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen3/qwen3_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/qwen3/qwen3_reranker.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Reranker-4B`, `tuner_type=lora`, `lora_rank=8`, `attn_impl=flash_attn`, `torch_dtype=bfloat16`, `max_length=4096`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen3/qwen3_vl_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/qwen3/qwen3_vl_reranker.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-VL-Reranker-8B`, `tuner_type=lora`, `lora_rank=8`, `attn_impl=flash_attn`, `torch_dtype=bfloat16`, `max_length=4096`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`train_generative_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_generative_reranker.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Reranker-4B`, `tuner_type=full`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`train_generative_reranker_listwise.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_generative_reranker_listwise.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Reranker-4B`, `tuner_type=full`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`train_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker.sh) | `swift sft`, `model=iic/gte-reranker-modernbert-base`, `tuner_type=full`, `per_device_train_batch_size=64`, `gradient_accumulation_steps=1`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`train_reranker_auto_patch.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker_auto_patch.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=4`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`train_reranker_listwise.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker_listwise.sh) | `swift sft`, `model=iic/gte-reranker-modernbert-base`, `tuner_type=full`, `per_device_train_batch_size=64`, `gradient_accumulation_steps=1`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`train_reranker_mm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker_mm.sh) | `swift sft`, `model=JinaAI/jina-reranker-m0`, `tuner_type=lora`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `attn_impl=flash_attn`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 分类与回归训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`bert/deploy.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/deploy.sh) | `swift deploy`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`bert/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`bert/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/sft.sh) | `swift sft`, `model=AI-ModelScope/bert-base-chinese`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`multi_label/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/multi_label/infer.py) | `TransformersEngine` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`multi_label/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/multi_label/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`multi_label/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/multi_label/sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-0.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`multi_label/vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/multi_label/vlm.sh) | `swift sft`, `model=Qwen/Qwen3-VL-4B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen2_5/deploy.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/deploy.sh) | `swift deploy`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`qwen2_5/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`qwen2_5/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-0.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen2_5_omni/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5_omni/infer.py) | `TransformersEngine` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`qwen2_5_omni/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5_omni/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`qwen2_5_omni/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5_omni/sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-Omni-3B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`regression/deploy.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/deploy.sh) | `swift deploy`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`regression/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`regression/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-0.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Agent 微调与损失加权

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/deepseek_r1.sh) | `swift sft`, `model=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=8192`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`glm4.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/glm4.sh) | `swift sft`, `deepspeed`, `model=ZhipuAI/GLM-4-9B-0414`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=8192`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`loss_scale/infer_lora.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/infer_lora.py) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-3B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`loss_scale/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-3B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `use_liger_kernel=true`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen2_5.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/qwen2_5.sh) | `swift sft`, `model=Qwen/Qwen2.5-3B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=8192`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 推理模型微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/deepseek_r1.sh) | `swift sft`, `model=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `use_liger_kernel=true`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen3_demo1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo1.sh) | `swift sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `use_liger_kernel=true`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen3_demo2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo2.sh) | `swift sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `use_liger_kernel=true`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 缓存数据集训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/dpo.sh) | `swift export`, `megatron rlhf`, `model=Qwen/Qwen3-VL-30B-A3B-Instruct`, `rlhf_type=dpo`, `tuner_type=full`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `freeze_llm=false`, `freeze_vit=true`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=0.4`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 缓存阶段之后，Megatron 用 Qwen3-VL-30B 做全参 DPO。训练权重、独立参考权重、FP32 梯度缓冲及未卸载的 Adam 状态同时占用 GPU，超过 8 卡。 |
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/mcore.sh) | `swift export`, `megatron sft`, `swift infer`, `model=Qwen/Qwen3-30B-A3B-Base`, `tuner_type=lora`, `lora_rank=32`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `adapters=megatron_output/Qwen3-30B-A3B-Base/vx-xxx/checkpoint-xxx`, `attn_impl=flash_attn`, `max_new_tokens=512`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3/0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`pretrained.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/pretrained.sh) | `swift export`, `swift pt`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `max_length=8192`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/reranker.sh) | `swift export`, `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Reranker-4B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `max_length=8192`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`seq_cls.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/seq_cls.sh) | `swift export`, `swift sft`, `swift infer`, `model=Qwen/Qwen2.5-Omni-3B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=2`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `attn_impl=flash_attn`, `adapters=output/Qwen2.5-Omni-3B/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/sft.sh) | `swift export`, `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_length=8192`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/vlm.sh) | `swift export`, `swift sft`, `deepspeed`, `swift infer`, `model=Qwen/Qwen2.5-Omni-7B/output/Qwen2.5-Omni-7B/vx-xxx/checkpoint-xxx`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `deepspeed=zero2`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `max_new_tokens=512`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3/0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 早停训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`lora_sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop/lora_sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 新增特殊 token 微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens/merge_lora.sh) | `swift export`, `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx/output/vx-xxx/checkpoint-xxx-merged`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens/train.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `attn_impl=flash_attn`, `lora_rank=16`, `gradient_accumulation_steps=1`, `max_length=2048`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 序列打包训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/dpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero3`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`dpo_vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/dpo_vlm.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `deepspeed=zero3`, `max_length=8192`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`liger_kernel.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/liger_kernel.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=16384`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`llm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/llm.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=4`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen2_5_omni.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/qwen2_5_omni.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-Omni-7B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `max_length=4096`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`qwen2_5_vl.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/qwen2_5_vl.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`streaming.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing/streaming.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero2`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 无填充训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dpo_vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free/dpo_vlm.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `deepspeed=zero3`, `max_length=4096`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=1`, `max_length=8192`, `deepspeed=zero3`, `use_liger_kernel=true`, `attn_impl=flash_attn`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 生成式训练评估

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 拒绝采样微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`rft.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft/rft.py) | `swift sample`, `deepspeed`, `swift eval`, `model={model}`, `max_length=2048`, `max_new_tokens=768`, `orm_model=math`, `prm_model=Qwen/Qwen2.5-Math-PRM-7B`, `deepspeed=zero3`, `rlhf_type=dpo`, `tuner_type=full`, `per_device_train_batch_size=2`, `gradient_accumulation_steps={ga}`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES={device}/0`, `NPROC_PER_NODE={get_device_count()}`, `model_literal=Qwen/Qwen2.5-Math-7B-Instruct` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 流式数据训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`lazy_tokenize.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming/lazy_tokenize.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`streaming.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming/streaming.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Agent 服务部署

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/client.py) | `CUDA_VISIBLE_DEVICES=0` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/server.sh) | `swift deploy`, `model=Qwen/Qwen2.5-7B-Instruct`, `infer_backend=vllm`, `vllm_gpu_memory_utilization=0.9`, `vllm_max_model_len=8192`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## BERT 服务部署

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/client.py) | — | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | `swift deploy`, `adapters=swift/test_bert`, `infer_backend=transformers`, `max_length=512`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## 向量嵌入服务

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen3-Embedding-0.6B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `swift deploy`, `model=Qwen/Qwen3-Embedding-0.6B`, `infer_backend=sglang`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 重排序服务

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=BAAI/bge-reranker-v2-m3` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`client_generative.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client_generative.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen3-Reranker-0.6B` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | `swift deploy`, `model=BAAI/bge-reranker-v2-m3`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 奖励模型服务

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model/client.py) | — | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model/server.sh) | `swift deploy`, `model=Shanghai_AI_Laboratory/internlm2-1_8b-reward`, `infer_backend=transformers`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 序列分类服务

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/client.py) | `DeployArguments`, `CUDA_VISIBLE_DEVICES=0` | **客户端或上游服务输入**. 本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。 |
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | `swift deploy`, `model=/your/seq_cls/checkpoint-xxx`, `infer_backend=vllm`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## FlashAttention 3 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3/mcore.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Base`, `tuner_type=lora`, `lora_rank=32`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3/transformers.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `attn_impl=flash_attention_3`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_length=16384`, `deepspeed=zero3`, `use_liger_kernel=true`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. 原命令显式选择 FlashAttention 3，需要 Hopper。 |

## Liger 加速训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=8192`, `deepspeed=zero3`, `attn_impl=flash_attn`, `use_liger_kernel=true`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## MoE 模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`llama4.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/llama4.sh) | `swift sft`, `deepspeed`, `model=meta-llama/Llama-4-Scout-17B-16E-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=4`, `gradient_checkpointing=true`, `max_length=2048`, `deepspeed=zero3`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. Llama 4 Scout BF16 LoRA + ZeRO-3，无参数卸载。约 109B 总参数，仅 BF16 权重约 203 GiB，超过 8 卡总显存。 |
| [`qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/qwen3_moe.sh) | `swift sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 自定义损失缩放训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/plugins/loss_scale.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/loss_scale.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Phi-4 多模态自定义调优器训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/plugins/tuner_phi4_mm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh) | `swift sft`, `model=LLM-Research/Phi-4-multimodal-instruct`, `tuner_type=dummy`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 蒸馏数据采样

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`distill.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill/distill.sh) | `swift sample`, `model=qwen-max`, `max_length=2048`, `max_new_tokens=768`, `orm_model=math`, `prm_model=Qwen/Qwen2.5-Math-PRM-7B`, [distill.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill/distill.yaml) | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 模型生成数据采样

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`sample.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample/sample.sh) | `swift sample`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `max_length=2048`, `max_new_tokens=768`, `orm_model=math`, `prm_model=Qwen/Qwen2.5-Math-PRM-7B`, [sampling.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample/sampling.yaml) | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 自定义模型、数据集与模板

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dataset.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/dataset.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `infer_backend=transformers`, `max_new_tokens=256`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`model.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/model.py) | `TransformersEngine` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`model_hf.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/model_hf.py) | `TransformersEngine` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`my_qwen2_5_omni/my_register.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/my_qwen2_5_omni/my_register.py) | `TransformersEngine`, `model_literal=Qwen/Qwen2.5-Omni-3B/Qwen/Qwen2.5-Omni-7B` | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`my_qwen2_5_omni/test_register.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/my_qwen2_5_omni/test_register.py) | `TransformersEngine`, `model_literal=Qwen/Qwen2.5-Omni-7B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`my_qwen2_5_omni/train.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/my_qwen2_5_omni/train.py) | `SftArguments`, `model_literal=Qwen/Qwen2.5-Omni-7B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom/sft.sh) | `swift sft`, `model=AI-ModelScope/Nemotron-Mini-4B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 激活值 CPU 卸载训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload/train.sh) | `swift sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_checkpointing=false`, `gradient_accumulation_steps=16`, `max_length=4096`, `fsdp=./examples/ascend/activation_cpu_offload/fsdp2.json`, `NPROC_PER_NODE=2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |

## Ollama 模型导出

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`export/ollama.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh) | `swift export`, `model=Qwen/Qwen2.5-1.5B-Instruct` | **无需 CUDA 资源**. 命令显式在 CPU 上执行，或该入口只生成/发布文件。 |

## 模型发布到 Hub

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`export/push_to_hub.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh) | `swift export`, `adapters=output/vx-xxx/checkpoint-xxx`, `push_to_hub=true` | **无需 CUDA 资源**. 命令显式在 CPU 上执行，或该入口只生成/发布文件。 |

## Agent 推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_agent.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py) | `TransformersEngine`, `VllmEngine`, `LmdeployEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-1.5B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## BERT 分类推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## 向量嵌入推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_embedding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py) | `TransformersEngine`, `model_literal=Qwen/Qwen3-Embedding-4B/Qwen/Qwen3-VL-Embedding-2B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 视觉定位推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_grounding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## 多模态推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py) | `TransformersEngine`, `VllmEngine`, `LmdeployEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-Omni-7B/Qwen/Qwen2.5-VL-3B-Instruct/OpenGVLab/InternVL2_5-1B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 重排序推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_reranker.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) | `TransformersEngine`, `model_literal=Qwen/Qwen3-Reranker-4B/Qwen/Qwen3-VL-Reranker-2B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 奖励模型推理

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_reward_model.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Shanghai_AI_Laboratory/internlm2-1_8b-reward` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 推理输出解析

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer/demo_vllm_reasoning_parser.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py) | `VllmEngine`, `model_literal=Qwen/Qwen3-8B` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 音频模型微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/audio.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh) | `swift sft`, `model=Qwen/Qwen2-Audio-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 图像描述微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/caption.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 视觉定位微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/grounding.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh) | `swift sft`, `model=Qwen/Qwen2-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 文字识别微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/ocr.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 视频理解微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/video.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## DFT 动态微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/full/dft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-Math-1.5B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=32`, `max_length=2048`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## 多模态 KTO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/multimodal/rlhf/kto.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=kto`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `deepspeed=zero2`, `max_length=4096`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Muon 优化器训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/optimizer/muon.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `optimizer=muon`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## MuonClip 优化器训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/optimizer/muonclip.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh) | `swift sft`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `tuner_type=lora`, `optimizer=muonclip`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `max_length=2048`, `nproc_per_node=1`, `CUDA_VISIBLE_DEVICES=0`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## AdaLoRA 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=adalora`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## adapter 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=adapter`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## boft 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=boft`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## bone 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=bone`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## DoRA 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## GaLore 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train_galore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore/train_galore.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `use_galore=true`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`train_qgalore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore/train_qgalore.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `use_galore=true`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## lisa 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `lisa_activated_layers=2`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## llamapro 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=llamapro`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## longlora 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora/train.sh) | `swift sft`, `model=LLM-Research/Meta-Llama-3.1-8B-Instruct`, `tuner_type=longlora`, `attn_impl=flash_attn`, `gradient_accumulation_steps=16`, `lora_rank=8`, `max_length=10000`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## lora-ga 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga/train.sh) | `swift sft`, `model=Qwen/Qwen2-1.5B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## neftune 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## olora 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## pissa 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## reft 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=reft`, `per_device_train_batch_size=1`, `gradient_checkpointing=false`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## unsloth 高效微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## GSPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/gspo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `torch_dtype=bfloat16`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_max_model_len=16384`, `max_completion_length=8192`, `offload_optimizer=true`, `offload_model=true`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## RLOO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/rloo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=16384`, `tuner_type=lora`, `torch_dtype=bfloat16`, `max_completion_length=1024`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `offload_model=true`, `offload_optimizer=true`, `deepspeed=zero2`, `attn_impl=flash_attention_2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## REINFORCE++ 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/reinforce_plus_plus.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.8`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=16384`, `tuner_type=lora`, `torch_dtype=bfloat16`, `max_completion_length=1024`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=4`, `offload_model=true`, `offload_optimizer=true`, `deepspeed=zero1`, `attn_impl=flash_attention_2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## SAPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/sapo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=8192`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_length=4096`, `max_completion_length=4096`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `offload_model=true`, `offload_optimizer=true`, `deepspeed=zero1`, `attn_impl=flash_attention_2`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## FIPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/fipo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh) | `swift rollout`, `swift rlhf`, `model=Qwen/Qwen2.5-1.5B-Instruct`, `rlhf_type=grpo`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=4096`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=2`, `sequence_parallel_size=2`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=2/0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## CHORD 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/chord.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_max_model_len=8192`, `max_completion_length=4096`, `offload_optimizer=true`, `offload_model=true`, `deepspeed=zero3`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## REAL 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train/grpo/internal/real.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh) | `swift rollout`, `swift rlhf`, `deepspeed`, `model=Qwen/Qwen3-1.7B`, `rlhf_type=grpo`, `use_vllm=true`, `vllm_mode=server`, `tuner_type=full`, `torch_dtype=bfloat16`, `max_completion_length=4096`, `per_device_train_batch_size=8`, `gradient_accumulation_steps=1`, `deepspeed=zero2`, `CUDA_VISIBLE_DEVICES=2/0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## All-to-all 并行训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all/infer.sh) | `swift infer`, `model=BAAI/Emu3-Gen`, `infer_backend=transformers`, `max_new_tokens=40960`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all/train.sh) | `swift sft`, `model=BAAI/Emu3-Gen`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_length=1024`, `nproc_per_node=2`, `NPROC_PER_NODE=$nproc_per_node`, `CUDA_VISIBLE_DEVICES=0,2` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## 多卡分布式训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ddp/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/ddp/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`ddp_device_map/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/ddp_device_map/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`deepspeed/train_zero2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/deepspeed/train_zero2.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero2`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`deepspeed/train_zero3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/deepspeed/train_zero3.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `max_length=2048`, `deepspeed=zero3`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=$nproc_per_node` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`device_map/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/device_map/train.sh) | `swift sft`, `model=Qwen/Qwen2.5-VL-72B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`fsdp2_lora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/fsdp2_lora/train.sh) | `accelerate launch`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_checkpointing=false`, `max_length=2048`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`fsdp_qlora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu/fsdp_qlora/train.sh) | `accelerate launch`, `model=Qwen/Qwen2.5-72B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `quant_bits=4`, `lora_rank=8`, `gradient_checkpointing=true`, `max_length=2048`, `nproc_per_node=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。 |
| [`yaml/deepspeed/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/deepspeed/infer.sh) | `swift infer`, `deepspeed`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=1024`, `CUDA_VISIBLE_DEVICES=0`, [infer.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/deepspeed/infer.yaml) | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`yaml/deepspeed/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/deepspeed/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `torch_dtype=bfloat16`, `tuner_type=lora`, `lora_rank=8`, `max_length=2048`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `deepspeed=zero2`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1`, [sft.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/deepspeed/sft.yaml) | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 多机分布式训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`accelerate/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node1.sh) | `accelerate launch`, `DEEPSPEED`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `lora_rank=8`, `gradient_accumulation_steps=16`, `offload_optimizer_device=none`, `offload_param_device=none`, `num_machines=2`, `num_processes=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, [multi_node.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/multi_node.yaml) | **多机待确认**. 2 节点 × 4 卡，需确认联合分配和节点间通信。 |
| [`accelerate/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node2.sh) | `accelerate launch`, `DEEPSPEED`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `lora_rank=8`, `gradient_accumulation_steps=16`, `offload_optimizer_device=none`, `offload_param_device=none`, `num_machines=2`, `num_processes=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, [multi_node.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/multi_node.yaml) | **多机待确认**. 2 节点 × 4 卡，需确认联合分配和节点间通信。 |
| [`deepspeed/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/deepspeed/train.sh) | `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `lora_rank=8`, `gradient_accumulation_steps=16` | **多机待确认**. 原 hostfile 配置 2 节点 × 2 卡，需确认联合分配和节点间通信。 |
| [`dlc/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/dlc/train.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=4`, `max_length=8192`, `deepspeed=zero2`, `NNODES=$WORLD_SIZE` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`ray/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/ray/sft.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attn`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `deepspeed=zero3`, [sft.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/ray/sft.yaml) | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`swift/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node1.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=8192`, `deepspeed=zero2`, `nnodes=2`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=$nnodes`, `NPROC_PER_NODE=$nproc_per_node` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`swift/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node2.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=8192`, `deepspeed=zero2`, `nnodes=2`, `nproc_per_node=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=$nnodes`, `NPROC_PER_NODE=$nproc_per_node` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`torchrun/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node1.sh) | `torchrun`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=8192`, `deepspeed=zero2`, `nnodes=2/$nnodes`, `nproc_per_node=4/$nproc_per_node`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `node_rank=0` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |
| [`torchrun/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node2.sh) | `torchrun`, `deepspeed`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `max_length=8192`, `deepspeed=zero2`, `nnodes=2/$nnodes`, `nproc_per_node=4/$nproc_per_node`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `node_rank=1` | **资源不足**. Qwen2.5-7B-Instruct BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 24.8 GiB，还未计梯度。 |

## 序列并行训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`sequence_parallel.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel.sh) | `swift sft`, `model=Qwen/Qwen2.5-3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `max_length=65536`, `attn_impl=flash_attn`, `sequence_parallel_size=8`, `NPROC_PER_NODE=8` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`sequence_parallel_512k.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_512k.sh) | `swift sft`, `deepspeed`, `model=Qwen/QwQ-32B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=512000`, `use_liger_kernel=true`, `deepspeed=zero3_offload`, `attn_impl=flash_attn`, `sequence_parallel_size=8`, `NPROC_PER_NODE=8` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`sequence_parallel_dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_dpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=8`, `deepspeed=zero3`, `attn_impl=flash_attn`, `use_liger_kernel=true`, `sequence_parallel_size=4`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`sequence_parallel_emb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_emb.sh) | `swift sft`, `model=Qwen/Qwen3-Embedding-0.6B`, `tuner_type=full`, `per_device_train_batch_size=256`, `gradient_accumulation_steps=1`, `sequence_parallel_size=4`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`sequence_parallel_grpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_grpo.sh) | `swift rlhf`, `deepspeed`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-7B`, `tuner_type=full`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=2048`, `vllm_tensor_parallel_size=4`, `torch_dtype=bfloat16`, `max_length=2048`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=8`, `max_completion_length=1024`, `deepspeed=zero3`, `attn_impl=flash_attn`, `offload_optimizer=true`, `offload_model=true`, `sequence_parallel_size=4`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`sequence_parallel_qwen3_5.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_qwen3_5.sh) | `swift sft`, `model=Qwen/Qwen3.5-4B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `max_length=65535`, `attn_impl=flash_attn`, `sequence_parallel_size=4`, `NPROC_PER_NODE=8` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`sequence_parallel_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_reranker.sh) | `swift sft`, `model=Qwen/Qwen3-Reranker-0.6B`, `tuner_type=full`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8`, `sequence_parallel_size=4`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`sequence_parallel_seq_cls.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel/sequence_parallel_seq_cls.sh) | `swift sft`, `model=Qwen/Qwen2.5-0.5B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `sequence_parallel_size=2`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron 监督微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/megatron/train_sft_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/megatron/train_sft_full.sh) | `megatron sft`, `model=Qwen/Qwen3-4B`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/multi-node/megatron/node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/multi-node/megatron/node1.sh) | `megatron sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=1`, `context_parallel_size=1`, `micro_batch_size=1`, `NNODES=2`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/multi-node/megatron/node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/multi-node/megatron/node2.sh) | `megatron sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=1`, `context_parallel_size=1`, `micro_batch_size=1`, `NNODES=2`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`multi-node/node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node1.sh) | `megatron sft`, `model=Qwen/Qwen2.5-14B`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=2`, `NPROC_PER_NODE=4` | **资源不足**. Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |
| [`multi-node/node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node2.sh) | `megatron sft`, `model=Qwen/Qwen2.5-14B`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NNODES=2`, `NPROC_PER_NODE=4` | **资源不足**. Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/sft.sh) | `megatron sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tensor_model_parallel_size=2`, `micro_batch_size=16`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`yaml/megatron/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/megatron/infer.sh) | `swift infer`, `model=megatron_output/Qwen3.5-35B-A3B/vx-xxx/checkpoint-xxx-merged`, `max_new_tokens=512`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, [infer.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/megatron/infer.yaml) | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`yaml/megatron/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/megatron/sft.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `max_length=2048`, `micro_batch_size=1`, `freeze_llm=false`, `freeze_vit=true`, `expert_model_parallel_size=4`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, [sft.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/yaml/megatron/sft.yaml) | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron 稠密模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`72b_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/72b_offload.sh) | `megatron sft`, `model=Qwen/Qwen2.5-72B-Instruct`, `tensor_model_parallel_size=8`, `micro_batch_size=1`, `max_length=8192`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=1`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen2.5-72B 全参。CPU 接管优化器状态，GPU 仍持有 BF16 权重和梯度缓冲。即使都按 2 字节计也约 268 GiB。 |
| [`qwen3_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/qwen3_32b.sh) | `megatron sft`, `model=Qwen/Qwen3-32B`, `tensor_model_parallel_size=8`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen3-32B Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 238 GiB，超过 8 卡总显存。 |

## Megatron 向量嵌入训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`qwen3_emb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding/qwen3_emb.sh) | `megatron sft`, `model=Qwen/Qwen3-Embedding-8B`, `tuner_type=full`, `tensor_model_parallel_size=2`, `micro_batch_size=16`, `max_length=8192`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`qwen3_vl_emb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding/qwen3_vl_emb.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-Embedding-8B`, `tuner_type=full`, `tensor_model_parallel_size=2`, `micro_batch_size=16`, `max_length=8192`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## Megatron 权重转换

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export/full.sh) | `megatron export`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export/lora.sh) | `megatron export`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `adapters=megatron_output/Qwen3-30B-A3B-Instruct-2507/vx-xxx/checkpoint-xxx-lora`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export/merge_lora.sh) | `megatron export`, `adapters=megatron_output/Qwen2.5-7B-Instruct/vx-xxx/checkpoint-xxx`, `tensor_model_parallel_size=2`, `torch_dtype=bfloat16`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |

## Megatron FP8 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`benchmark.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/benchmark.sh) | `megatron sft`, `model=Qwen/Qwen3-14B-FP8`, `fp8_recipe=blockwise`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`llm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/llm.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8`, `fp8_recipe=blockwise`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=4`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/lora.sh) | `megatron sft`, `megatron export`, `swift infer`, `model=Qwen/Qwen3.5-4B/megatron_output/Qwen3.5-4B/vx-xxx/checkpoint-xxx-merged`, `fp8_recipe=blockwise`, `tuner_type=lora`, `lora_rank=16`, `tensor_model_parallel_size=2`, `micro_batch_size=1`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `attention_backend=flash`, `adapters=megatron_output/Qwen3.5-4B/vx-xxx/checkpoint-xxx`, `NPROC_PER_NODE=2/1`, `CUDA_VISIBLE_DEVICES=0,1/0` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`quant.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/quant.sh) | `megatron export`, `model=Qwen/Qwen3.5-35B-A3B`, `fp8_recipe=blockwise`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/vlm.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-30B-A3B-Instruct-FP8`, `fp8_recipe=blockwise`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |

## Megatron GRPO 强化学习

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/grpo/megatron/qwen3_5_4b_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/grpo/megatron/qwen3_5_4b_lora.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-4B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.20`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=1024`, `max_length=256`, `max_completion_length=128`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=1`, `tuner_type=lora`, `lora_rank=8`, `attention_backend=flash`, `NPROC_PER_NODE=2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_5_full_grpo_megatron.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_5_full_grpo_megatron.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-35B-A3B`, `context_parallel_size=1`, `tensor_model_parallel_size=4`, `expert_model_parallel_size=8`, `pipeline_model_parallel_size=2`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.35`, `vllm_tensor_parallel_size=4`, `vllm_max_model_len=16384`, `max_length=8192`, `max_completion_length=8192`, `tuner_type=full`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `optimizer_cpu_offload=true`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_5_lora_grpo_megatron.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_megatron.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-35B-A3B`, `context_parallel_size=1`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `pipeline_model_parallel_size=2`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_tensor_parallel_size=4`, `vllm_max_model_len=16384`, `max_length=8192`, `max_completion_length=8192`, `tuner_type=lora`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`dense_colocate.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/dense_colocate.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=4`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.7`, `vllm_max_model_len=10240`, `max_length=8192`, `max_completion_length=2048`, `tuner_type=full`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`dense_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/dense_server.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=4`, `use_vllm=true`, `vllm_mode=server`, `max_length=8192`, `max_completion_length=2048`, `tuner_type=full`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5`, `NPROC_PER_NODE=6` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`moe_colocate_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/moe_colocate_full.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `context_parallel_size=1`, `tensor_model_parallel_size=4`, `expert_model_parallel_size=4`, `pipeline_model_parallel_size=2`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.4`, `vllm_tensor_parallel_size=8`, `vllm_max_model_len=16384`, `max_length=8192`, `max_completion_length=8192`, `tuner_type=full`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `optimizer_cpu_offload=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`moe_colocate_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/moe_colocate_lora.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `context_parallel_size=2`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `pipeline_model_parallel_size=2`, `micro_batch_size=2`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.3`, `vllm_tensor_parallel_size=4`, `vllm_max_model_len=16384`, `max_length=8192`, `max_completion_length=8192`, `tuner_type=lora`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`multi_turn/frozen_lake.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/multi_turn/frozen_lake.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_max_model_len=6632`, `max_length=6120`, `max_completion_length=512`, `tuner_type=lora`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`multi_turn/frozen_lake_plugin.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/multi_turn/frozen_lake_plugin.py) | — | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`multi_turn/frozen_lake_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/multi_turn/frozen_lake_server.sh) | `swift rollout`, `megatron rlhf`, `model=Qwen/Qwen3.5-2B`, `vllm_data_parallel_size=4`, `max_length=6120`, `vllm_max_model_len=6632`, `rlhf_type=grpo`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=server`, `max_completion_length=512`, `tuner_type=lora`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3/4,5,6,7`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`opd_rl.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/opd_rl.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-9B`, `expert_model_parallel_size=1`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=1`, `micro_batch_size=2`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=12288`, `freeze_vit=false`, `max_length=4096`, `max_completion_length=2048`, `tuner_type=lora`, `lora_rank=8`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`models/qwen3_5/mcore_grpo_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/mcore_grpo_moe.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-35B-A3B`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `expert_model_parallel_size=8`, `pipeline_model_parallel_size=1`, `micro_batch_size=1`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=2`, `vllm_max_model_len=9192`, `max_length=1000`, `max_completion_length=8192`, `tuner_type=lora`, `offload_model=true`, `offload_bridge=false`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron LoRA 微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/train/qwen3/qwen3_lora_megatron.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3/qwen3_lora_megatron.sh) | `megatron sft`, `model=Qwen/Qwen3-8B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_lora_megatron_npu.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `expert_model_parallel_size=16`, `micro_batch_size=2`, `max_length=1024`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_lora_megatron_npu_a3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu_a3.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_5/qwen3_lora_megatron_npu_a5.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu_a5.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=2`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_next/qwen3_next_megatron.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_next/qwen3_next_megatron.sh) | `megatron sft`, `model=Qwen/Qwen3-Next-80B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=1024`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/dense.sh) | `megatron sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `micro_batch_size=16`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`loss_scale.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/loss_scale.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Base`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/moe.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/mtp.sh) | `megatron sft`, `model=ZhipuAI/GLM-4.5-Air`, `tuner_type=lora`, `lora_rank=32`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) 共 106B 参数。Megatron LoRA 使用未量化 BF16 底座，权重约 197.4 GiB，已超 8 卡总显存。 |
| [`new_special_tokens.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/new_special_tokens.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=32`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/qwen3_235b.sh) | `megatron sft`, `model=Qwen/Qwen3-235B-A22B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `expert_model_parallel_size=8`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |

## Megatron Bridge 全参及 LoRA 微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full/dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/full/dense.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-8B-Instruct`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`full/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/full/moe.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `pipeline_model_parallel_size=2`, `tensor_model_parallel_size=4`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **资源不足**. Qwen3-30B-A3B-Instruct-2507 Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 224 GiB，超过 8 卡总显存。 |
| [`lora/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/lora/moe.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora/new_special_tokens.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/lora/new_special_tokens.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=32`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora/seq_cls.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/lora/seq_cls.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-8B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron MoE 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`deepseek_v3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/deepseek_v3.sh) | `megatron sft`, `model=moonshotai/Moonlight-16B-A3B-Instruct`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Moonlight-16B-A3B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 238 GiB。 |
| [`moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/moe.sh) | `megatron sft`, `model=Qwen/Qwen1.5-MoE-A2.7B`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/qwen3_moe.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Base`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NNODES=$WORLD_SIZE` | **资源不足**. Qwen3-30B-A3B-Base Megatron 全参训练，默认 Adam，无优化器卸载。仅两份 FP32 Adam 矩约 224 GiB，超过 8 卡总显存。 |
| [`qwen3_moe_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/qwen3_moe_offload.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Base`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=1`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron 多模态训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`ascend/train/qwen3_omni/qwen3_omni_full_mindspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_omni/qwen3_omni_full_mindspeed.sh) | `megatron sft`, `model=Qwen/Qwen3-Omni-30B-A3B-Instruct`, `freeze_llm=false`, `freeze_vit=true`, `expert_model_parallel_size=8`, `expert_tensor_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=2`, `micro_batch_size=1`, `max_length=1024`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A3.sh) | `megatron sft`, `model=Qwen/Qwen3-Omni-30B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `expert_model_parallel_size=8`, `micro_batch_size=2`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A5.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A5.sh) | `megatron sft`, `model=${MODEL_PATH}/Qwen/Qwen3-Omni-30B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `expert_model_parallel_size=8`, `micro_batch_size=4`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=8` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`ascend/train/qwen3_vl/moe_full_mindspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/train/qwen3_vl/moe_full_mindspeed.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-30B-A3B-Instruct`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=16` | **其他设备原例**. 原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。 |
| [`dense/full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/dense/full.sh) | `megatron sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`dense/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/dense/lora.sh) | `megatron sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora_llm_vit_full/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/lora_llm_vit_full/sft.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora_llm`, `lora_rank=8`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`moe/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/moe/lora.sh) | `megatron sft`, `model=OpenGVLab/InternVL3_5-30B-A3B`, `tuner_type=lora`, `lora_rank=8`, `freeze_llm=false`, `freeze_vit=true`, `expert_model_parallel_size=2`, `micro_batch_size=1`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`omni/dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/omni/dense.sh) | `megatron sft`, `model=Qwen/Qwen2.5-Omni-7B`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=4096`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`omni/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/omni/moe.sh) | `megatron sft`, `model=Qwen/Qwen3-Omni-30B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `freeze_llm=false`, `freeze_vit=true`, `expert_model_parallel_size=2`, `micro_batch_size=1`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron 重排序训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`qwen3_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker/qwen3_reranker.sh) | `megatron sft`, `model=Qwen/Qwen3-Reranker-8B`, `tuner_type=full`, `tensor_model_parallel_size=2`, `micro_batch_size=2`, `max_length=4096`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |
| [`qwen3_vl_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker/qwen3_vl_reranker.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-Reranker-8B`, `tuner_type=full`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=4096`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## Megatron 序列分类训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls/full.sh) | `megatron sft`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=2`, `max_length=8192`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`lora/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls/lora/infer.sh) | `swift infer`, `model=megatron_output/Qwen3-30B-A3B-Instruct-2507/vx-xxx/checkpoint-xxx`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`lora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls/lora/train.sh) | `megatron sft`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron DPO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/lora/dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/dpo.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`megatron/multimodal/dense/dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/dense/dpo.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=full`, `tensor_model_parallel_size=4`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`megatron/multimodal/moe/full_dpo_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/moe/full_dpo_offload.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=OpenGVLab/InternVL3_5-30B-A3B`, `tuner_type=full`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `pipeline_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=16384`, `freeze_llm=false`, `freeze_vit=true`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=0.65`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. InternVL3.5-30B 全参 DPO 同时加载策略和参考模型，视觉与对齐层冻结。未卸载的语言模型 Adam 状态加上策略、梯度缓冲及独立参考权重，超过 8 卡预算。 |
| [`dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/dense.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen2.5-7B-Instruct`, `tensor_model_parallel_size=4`, `micro_batch_size=8`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`group_by_length.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/group_by_length.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen3-4B-Instruct-2507`, `tensor_model_parallel_size=4`, `micro_batch_size=4`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/moe.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=1`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen3-30B 全参 DPO。训练权重、FP32 梯度缓冲及独立参考权重约 224 GiB，即使优化器全部卸载也超限。 |
| [`packing.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/packing.sh) | `megatron rlhf`, `rlhf_type=dpo`, `model=Qwen/Qwen3-4B-Instruct-2507`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron GKD 知识蒸馏

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd/dense.sh) | `megatron rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3-8B-Base`, `teacher_model=Qwen/Qwen3-32B`, `tuner_type=lora`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=1`, `pipeline_model_parallel_size=2`, `context_parallel_size=2`, `torch_dtype=bfloat16`, `micro_batch_size=2`, `max_length=8192`, `max_completion_length=8192`, `attention_backend=flash`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=16384`, `offload_teacher_model=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`multi_turn.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd/multi_turn.sh) | `megatron rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-4B`, `tuner_type=lora`, `tensor_model_parallel_size=2`, `torch_dtype=bfloat16`, `micro_batch_size=2`, `max_length=2048`, `max_completion_length=1024`, `attention_backend=flash`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.3`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=4096`, `offload_teacher_model=true`, `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NPROC_PER_NODE=4` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`opsd.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd/opsd.sh) | `megatron rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3-4B`, `teacher_model=Qwen/Qwen3-4B`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.6`, `vllm_max_model_len=10240`, `tuner_type=lora`, `lora_rank=64`, `torch_dtype=bfloat16`, `micro_batch_size=2`, `max_length=8192`, `max_completion_length=2048`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`teacher_server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd/teacher_server.sh) | `megatron rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3.5-4B`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `context_parallel_size=1`, `expert_model_parallel_size=1`, `torch_dtype=bfloat16`, `micro_batch_size=2`, `max_length=$max_prompt_length`, `max_completion_length=$max_completion_length`, `attention_backend=flash`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.5`, `vllm_tensor_parallel_size=1`, `vllm_max_model_len=$max_total_length`, `CUDA_VISIBLE_DEVICES=1,2`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron KTO 偏好优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto/dense.sh) | `megatron rlhf`, `rlhf_type=kto`, `model=Qwen/Qwen2.5-7B-Instruct`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto/moe.sh) | `megatron rlhf`, `rlhf_type=kto`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron 奖励模型训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`dense.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm/dense.sh) | `megatron rlhf`, `rlhf_type=rm`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tensor_model_parallel_size=2`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm/moe.sh) | `megatron rlhf`, `rlhf_type=rm`, `model=Qwen/Qwen3-30B-A3B-Instruct-2507`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Ray 调度的 Megatron GKD 蒸馏

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`run.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd/run.sh) | `megatron rlhf`, `rlhf_type=gkd`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-4B`, `micro_batch_size=1`, `max_length=8192`, `max_completion_length=8192`, `attention_backend=flash`, `use_vllm=true`, `colocate_groups=[[train, rollout]]`, `offload_model=true`, `offload_optimizer=true`, `offload_teacher_model=true`, `gpus=4`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `pipeline_model_parallel_size=1`, `expert_model_parallel_size=1`, `context_parallel_size=1`, `vllm_tensor_parallel_size=2`, `vllm_gpu_memory_utilization=0.4`, `vllm_max_model_len=16384`, `CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}`, [rollout_colocate_teacher_colocate.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd/rollout_colocate_teacher_colocate.yaml) | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Ray 调度的 Megatron GRPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`multi_turn/frozen_lake_colocate.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/multi_turn/frozen_lake_colocate.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `micro_batch_size=1`, `max_length=6120`, `max_completion_length=512`, `vllm_max_model_len=6632`, `attention_backend=flash`, `use_vllm=true`, `colocate_groups=[[train, rollout]]`, `offload_model=true`, `offload_optimizer=true`, `gpus=8`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `context_parallel_size=1`, `vllm_tensor_parallel_size=1`, `vllm_gpu_memory_utilization=0.5`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, [frozen_lake_colocate.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/multi_turn/frozen_lake_colocate.yaml) | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`run_colocate.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/run_colocate.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `micro_batch_size=2`, `max_length=4096`, `max_completion_length=4096`, `attention_backend=flash`, `use_vllm=true`, `colocate_groups=[[train, rollout]]`, `offload_model=true`, `offload_optimizer=true`, `gpus=4`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `vllm_tensor_parallel_size=1`, `vllm_gpu_memory_utilization=0.4`, `vllm_max_model_len=8192`, `CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}`, [ray_grpo_colocate.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/ray_grpo_colocate.yaml) | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`run_opd.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/run_opd.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen3.5-2B`, `teacher_model=Qwen/Qwen3.5-9B`, `micro_batch_size=2`, `max_length=2048`, `max_completion_length=2048`, `attention_backend=flash`, `use_vllm=true`, `colocate_groups=[[train, rollout]]`, `offload_model=true`, `offload_optimizer=true`, `offload_teacher_model=true`, `gpus=4`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `vllm_tensor_parallel_size=1`, `vllm_gpu_memory_utilization=0.4`, `vllm_max_model_len=4096`, `CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3}`, [opd_rl_colocate.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/opd_rl_colocate.yaml) | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |
| [`run_separate.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/run_separate.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `micro_batch_size=2`, `max_length=4096`, `max_completion_length=4096`, `attention_backend=flash`, `use_vllm=true`, `gpus=4`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=1`, `vllm_tensor_parallel_size=1`, `vllm_gpu_memory_utilization=0.8`, `vllm_max_model_len=8192`, `CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}`, [ray_grpo_separate.yaml](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo/ray_grpo_separate.yaml) | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron 预训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/pretrain.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh) | `megatron pt`, `model=Qwen/Qwen2.5-7B`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron 对话微调

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/base_to_chat.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh) | `megatron sft`, `model=Qwen/Qwen2.5-14B`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=8192`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen2.5-14B Megatron 全参 Adam，无卸载。即使梯度按 BF16 计，权重、梯度、FP32 主权重及优化器矩合计至少约 209 GiB。 |

## Megatron 长上下文训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/long_text.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh) | `megatron sft`, `model=Qwen/Qwen2.5-7B`, `tensor_model_parallel_size=4`, `micro_batch_size=1`, `max_length=32768`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron Muon 优化

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/muon.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh) | `megatron sft`, `model=Qwen/Qwen2.5-7B-Instruct`, `optimizer=dist_muon`, `tensor_model_parallel_size=2`, `micro_batch_size=16`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Megatron SAPO 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/grpo/sapo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh) | `megatron rlhf`, `rlhf_type=grpo`, `model=Qwen/Qwen2.5-VL-3B-Instruct`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=2`, `use_vllm=true`, `vllm_mode=colocate`, `vllm_gpu_memory_utilization=0.7`, `vllm_max_model_len=8192`, `max_length=4096`, `max_completion_length=4096`, `tuner_type=full`, `offload_model=true`, `offload_optimizer=true`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## Megatron REAL 训练

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`megatron/grpo/real.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh) | `swift rollout`, `megatron rlhf`, `model=Qwen/Qwen2.5-0.5B-Instruct`, `rlhf_type=grpo`, `context_parallel_size=1`, `tensor_model_parallel_size=1`, `pipeline_model_parallel_size=1`, `micro_batch_size=8`, `use_vllm=true`, `vllm_mode=server`, `max_completion_length=2048`, `tuner_type=full`, `attention_backend=flash`, `CUDA_VISIBLE_DEVICES=2/0,1`, `NPROC_PER_NODE=2` | **需显存预检**. 分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。 |

## 自我认知微调 Notebook

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.ipynb) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-3B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.sh) | `swift infer`, `adapters=output/vx-xxx/checkpoint-xxx`, `max_new_tokens=2048`, `CUDA_VISIBLE_DEVICES=0` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`self-cognition-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/self-cognition-sft.ipynb) | `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2.5-3B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/sft.sh) | `swift sft`, `model=Qwen/Qwen2.5-3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 视觉定位 Notebook

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`zh.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding/zh.ipynb) | `swift sft`, `swift export`, `swift infer`, `TransformersEngine`, `model=Qwen/Qwen2.5-VL-7B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `adapters=output/vx-xxx/checkpoint-xxx/swift/test_grounding`, `push_to_hub=true`, `max_new_tokens=512`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## 文字识别 Notebook

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/infer.ipynb) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2-VL-2B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`ocr-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/ocr-sft.ipynb) | `CUDA_VISIBLE_DEVICES=0`, `model_literal=Qwen/Qwen2-VL-2B-Instruct` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Megatron 训练测速

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`deepspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark/deepspeed.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen2.5-14B`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_accumulation_steps=2`, `max_length=8192`, `deepspeed=zero2`, `attn_impl=flash_attn`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen2.5-14B BF16 全参 ZeRO-2，无卸载。8 卡时，每卡完整低精度权重加 FP32 主权重和 Adam 矩分片就约 45.6 GiB，还未计梯度。 |

## DeepSeek-OCR 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/infer.py) | `TransformersEngine`, `CUDA_VISIBLE_DEVICES=0`, `model_literal=deepseek-ai/DeepSeek-OCR` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/train.sh) | `swift sft`, `model=deepseek-ai/DeepSeek-OCR`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## DeepSeek-VL2 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2/train.sh) | `swift sft`, `model=deepseek-ai/deepseek-vl2-tiny`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Gemma 4 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`diffusion_gemma.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/diffusion_gemma.sh) | `swift sft`, `deepspeed`, `swift infer`, `model=google/diffusiongemma-26B-A4B-it`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `gradient_checkpointing=false`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=4`, `max_length=4096`, `deepspeed=zero2`, `adapters=output/vx-xxx/checkpoint-xxx`, `CUDA_VISIBLE_DEVICES=0,1/0`, `NPROC_PER_NODE=2` | **资源不足**. [DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it)共 25.2B 参数。ZeRO-2 在每卡保留完整 BF16 底座，约 46.9 GiB/卡。 |
| [`gemma4_unified.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/gemma4_unified.sh) | `megatron sft`, `model=google/gemma-4-12B-it`, `tuner_type=full`, `tensor_model_parallel_size=4`, `micro_batch_size=16`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `attention_backend=unfused`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. Gemma 4 Unified 约 11.95B 参数，音视频输入使用轻量投影。原 Megatron 全参 Adam 配方无卸载，FP32 梯度缓冲、主权重、Adam 矩和 BF16 权重合计约 200 GiB。 |
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/mcore.sh) | `megatron sft`, `model=google/gemma-4-26B-A4B-it`, `tuner_type=full`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `pipeline_model_parallel_size=2`, `micro_batch_size=8`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `attention_backend=unfused`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Gemma 4 26B A4B 约 25.2B 总参数。冻结约 0.55B 的视觉编码器后，语言模型仍进行全参 Adam 更新，无卸载，仅两份 FP32 优化器矩和 BF16 权重就超过八卡预算。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/train.sh) | `swift sft`, `deepspeed`, `model=google/gemma-4-E2B-it`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=4096`, `deepspeed=zero2`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## GLM-4.6V 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`flash.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v/flash.sh) | `megatron sft`, `model=ZhipuAI/GLM-4.6V-Flash`, `tensor_model_parallel_size=2`, `freeze_llm=false`, `freeze_vit=true`, `micro_batch_size=1`, `max_length=2048`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v/mcore.sh) | `megatron sft`, `model=ZhipuAI/GLM-4.6V`, `tuner_type=lora`, `lora_rank=8`, `freeze_llm=false`, `freeze_vit=true`, `tensor_model_parallel_size=4`, `expert_tensor_parallel_size=1`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V) 共 106B 参数。Megatron LoRA 使用未量化 BF16 底座，权重约 197.4 GiB，已超 8 卡总显存。 |

## GPT-OSS 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`internvl3_5_gpt.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss/internvl3_5_gpt.sh) | `megatron sft`, `model=OpenGVLab/InternVL3_5-GPT-OSS-20B-A4B-Preview`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=2`, `max_length=4096`, `attention_backend=unfused`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss/mcore.sh) | `megatron sft`, `model=openai-mirror/gpt-oss-20b`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=2`, `micro_batch_size=8`, `max_length=2048`, `attention_backend=unfused`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss/train.sh) | `swift sft`, `model=openai-mirror/gpt-oss-20b`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Hunyuan-OCR 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr/train.sh) | `swift sft`, `model=Tencent-Hunyuan/HunyuanOCR`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=4`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## InternVL3 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3/train.sh) | `swift sft`, `model=OpenGVLab/InternVL3-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Keye 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye/train.sh) | `swift sft`, `model=Kwai-Keye/Keye-VL-1_5-8B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## Llama 4 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4/mcore.sh) | `megatron sft`, `swift infer`, `model=LLM-Research/Llama-4-Scout-17B-16E-Instruct/megatron_output/Llama-4-Scout-17B-16E-Instruct/vx-xxx/checkpoint-xxx`, `tuner_type=lora`, `lora_rank=8`, `freeze_llm=false`, `freeze_vit=true`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=4`, `max_length=4096`, `attention_backend=unfused`, `max_new_tokens=2048`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **资源不足**. Llama 4 Scout LoRA 的底座仍须加载约 109B 总参数。原 Megatron 配方无参数卸载或量化，BF16 权重约 203 GiB。 |

## MiniCPM-V 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh) | `swift sft`, `model=OpenBMB/MiniCPM-V-4.6`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=16`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Nemotron 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`lora_sft_hf.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron/lora_sft_hf.sh) | `swift sft`, `deepspeed`, `model=nv-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=4`, `max_length=2048`, `deepspeed=zero2`, `attn_impl=flash_attn`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`, `NPROC_PER_NODE=8` | **资源不足**. 30B BF16 LoRA + ZeRO-2。完整权重在每个 rank 复制，每卡仅底座权重约 56 GiB。 |
| [`lora_sft_megatron.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron/lora_sft_megatron.sh) | `megatron sft`, `model=nv-community/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `pipeline_model_parallel_size=1`, `micro_batch_size=1`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Ovis2 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2/train.sh) | `swift sft`, `model=AIDC-AI/Ovis2.5-2B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |

## PaddleOCR 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr/train.sh) | `swift sft`, `model=PaddlePaddle/PaddleOCR-VL-1.6`, `tuner_type=lora`, `torch_dtype=bfloat16`, `attn_impl=flash_attention_2`, `per_device_train_batch_size=16`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Qwen3.5 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/fp8.sh) | `megatron sft`, `model=Qwen/Qwen3.5-4B`, `fp8_recipe=blockwise`, `tuner_type=full`, `tensor_model_parallel_size=2`, `micro_batch_size=1`, `freeze_llm=false`, `freeze_vit=true`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **资源不足**. Transformer Engine 的 FP8 blockwise 配方要求 Hopper 或更新架构。 |
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/mcore.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=4`, `micro_batch_size=4`, `freeze_llm=false`, `freeze_vit=true`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`packing.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/packing.sh) | `megatron sft`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=full`, `tensor_model_parallel_size=4`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `freeze_llm=false`, `freeze_vit=true`, `max_length=32768`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=0.64`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. Qwen3.5-35B 全参训练保留 BF16 底座、FP32 梯度缓冲，以及未卸载的约 36% Adam 状态。冻结视觉组件后仍超过 8 卡总显存。 |
| [`transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/transformers.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3.5-35B-A3B`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `lora_rank=8`, `gradient_accumulation_steps=1`, `max_length=2048`, `deepspeed=zero3`, `NPROC_PER_NODE=4`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Qwen3-Next 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mcore.sh) | `megatron sft`, `model=Qwen/Qwen3-Next-80B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=4`, `micro_batch_size=1`, `max_length=4096`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **原并行配置需调整**. [模型配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)中 48 层、每层 512 个专家，专家权重的 BF16 存储约 144 GiB。原 EP=4、专家 TP=1 时每卡至少 36 GiB，增加数据并行副本不会缩小专家分片。 |
| [`mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mtp.sh) | `megatron sft`, `model=Qwen/Qwen3-Next-80B-A3B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `expert_model_parallel_size=4`, `micro_batch_size=2`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **原并行配置需调整**. [模型配置](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json)中 48 层、每层 512 个专家，专家权重的 BF16 存储约 144 GiB。原 EP=4、专家 TP=1 时每卡至少 36 GiB，增加数据并行副本不会缩小专家分片。 |
| [`transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/transformers.sh) | `swift sft`, `model=Qwen/Qwen3-Next-80B-A3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `lora_rank=8`, `gradient_accumulation_steps=2`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0,1,2,3` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Qwen3-Omni 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni/transformers.sh) | `swift sft`, `model=Qwen/Qwen3-Omni-30B-A3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=4`, `gradient_checkpointing=true`, `max_length=4096`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
| [`zero3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni/zero3.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-Omni-30B-A3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=8`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `gradient_checkpointing=true`, `max_length=4096`, `deepspeed=zero3`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |

## Qwen3-TTS 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/infer.py) | `model=output/Qwen3-TTS-12Hz-1.7B-Base/vx-xxx/checkpoint-xxx` | **按模型或输入确认**. 模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。 |
| [`prepare_data.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/prepare_data.py) | `model_literal=Qwen/Qwen3-TTS-Tokenizer-12Hz` | **辅助入口**. 作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。 |
| [`train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/train.sh) | `swift sft`, `model=Qwen/Qwen3-TTS-12Hz-1.7B-Base`, `tuner_type=full`, `torch_dtype=bfloat16`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=1`, `gradient_checkpointing=true`, `max_length=4096`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。 |

## Qwen3-VL 模型示例

| 脚本 | 模型与启动参数 | 适配判断 |
|---|---|---|
| [`mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-235B-A22B-Instruct`, `tuner_type=lora`, `lora_rank=8`, `tensor_model_parallel_size=2`, `expert_tensor_parallel_size=1`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=2048`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |
| [`mcore_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore_full.sh) | `megatron sft`, `model=Qwen/Qwen3-VL-30B-A3B-Instruct`, `tensor_model_parallel_size=2`, `expert_model_parallel_size=8`, `micro_batch_size=1`, `max_length=4096`, `optimizer_cpu_offload=true`, `optimizer_offload_fraction=0.2`, `attention_backend=flash`, `NPROC_PER_NODE=8`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 30B 级 BF16 全参训练，Adam 仅卸载 20%。以 30B 估算，权重加留在 GPU 的两份 FP32 Adam 矩约 235 GiB，超过 8 卡总显存。 |
| [`mixed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mixed.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-VL-4B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=1`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_checkpointing=true`, `gradient_accumulation_steps=2`, `max_length=4096`, `deepspeed=zero2`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **可尝试适配**. 模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。 |
| [`transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/transformers.sh) | `swift sft`, `model=Qwen/Qwen3-VL-235B-A22B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=4`, `gradient_checkpointing=true`, `max_length=2048`, `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` | **资源不足**. 235B 未量化权重按 BF16 约 438 GiB。原配方无参数卸载，超过 8 卡合计约 192 GiB。 |
| [`zero3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/zero3.sh) | `swift sft`, `deepspeed`, `model=Qwen/Qwen3-VL-30B-A3B-Instruct`, `tuner_type=lora`, `torch_dtype=bfloat16`, `per_device_train_batch_size=16`, `attn_impl=flash_attn`, `lora_rank=8`, `freeze_vit=true`, `gradient_accumulation_steps=1`, `gradient_checkpointing=true`, `max_length=2048`, `deepspeed=zero3`, `use_liger_kernel=true`, `NPROC_PER_NODE=2`, `CUDA_VISIBLE_DEVICES=0,1` | **需显存预检**. 按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。 |
