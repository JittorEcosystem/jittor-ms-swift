# CUDA-23: 新增特殊 token 微调

## 结论范围

在固定的 `jittor-ms-swift` 新仓版本上，通过公开 Swift SFT 入口，用一张 NVIDIA GPU 完成两步 LoRA SFT；随后在全新 Python 进程加载 checkpoint，验证新增 token 的 ID、embedding 行更新、CUDA logits 和有界生成。该记录只覆盖下列配置，不代表所有模型、精度、训练长度或其他芯片均已验收。

## 固定的软件与硬件

| 项目 | 值 |
|---|---|
| 集成仓 | `JittorEcosystem/jittor-ms-swift@08f2f16bd9859d438d79567e0bf51ecc20c76251` |
| 集成发行包 | `jittor-ms-swift 2.0.0.dev1` |
| 上游 Swift | `modelscope/ms-swift@ff5128777dd3dc5538f1a95fbcc29442c327d7d2`，`ms-swift 4.5.2` |
| Jittor 与 compat | `jittor 2.0.2` / `jittor-compat 2.0.2`，均来自 `0a23c2410cf3571e15200466b4caf4019f90d8cf` |
| 模型 | `Qwen/Qwen2-0.5B`，本地缓存权重 SHA-256 `9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad` |
| Python / CUDA | CPython 3.11；CUDA 12.2.140；driver 580.178.04；g++ 11.5.0；SM 89 |
| GPU | NVIDIA GeForce RTX 4090，节点 `cscg-qh04`。训练 allocation UUID `GPU-d813000b-1bfa-885e-cd61-0de97b365732`；reload allocation UUID `GPU-bc6be0a8-1baf-e4b1-738f-316f3e6754e9` |

## 执行与结果

任务脚本 [cuda23_special_tokens.sbatch](../../tools/training/cuda23_special_tokens.sbatch) 通过 [run_swift_cli_cuda.py](../../tools/training/run_swift_cli_cuda.py) 进入公开 `swift sft` CLI。关键参数为：

```text
--model Qwen/Qwen2-0.5B
--tuner_type lora
--new_special_tokens <100-token file>
--torch_dtype float32 --fp16 false
--num_train_epochs 1 --max_steps 2 --per_device_train_batch_size 1
--learning_rate 1e-4 --lora_rank 8 --lora_alpha 16
--target_modules all-linear --modules_to_save embed_tokens lm_head
--gradient_accumulation_steps 1 --gradient_checkpointing false
--save_strategy steps --save_steps 1 --max_length 128 --attn_impl eager
```

数据是固定 3 条训练样本；JSONL SHA-256 为 `a7035b7198db40d8c850395dd5501e47af34a79e25ed2843a3f0828d460f9afa`。新增 token 文件 SHA-256 为 `067db7ab5cc95193c0c37391b7335b912bbc122b3b31a8cf14a4d17f78ccf082`，与官方 100-token 文件一致。

| optimizer step | loss | grad norm | token accuracy |
|---:|---:|---:|---:|
| 1 | 4.60218334 | 49.26383972 | 0.25 |
| 2 | 3.54490781 | 70.36708069 | 0.38461538 |

初次用 `float32` 权重但保留 Swift 默认 `fp16=True` 时，两个 step 的梯度范数为 NaN，338 个 adapter tensor 都没有变化。将训练参数显式设为 `--fp16 false` 后，梯度有限，且已保存 token embedding 行真实更新；因此该精度设置是这份验证命令的必要部分。

## 新 token 与 checkpoint 证据

- 基础 tokenizer 长度为 151646；新增官方 100 个 special token 后长度为 151746。
- `<|99|>` 的新 token ID 为 **151745**。
- `embed_tokens` / `lm_head` 权重形状均为 `[151936, 896]`；表中包含此 ID，token 行有限。
- checkpoint-1 到 checkpoint-2 的 `embed_tokens` token 行 896/896 个标量均改变；行 SHA-256 从 `1adf3a138d6591935449a64386eaf41fd8bce9ac50ae3376e541a0f2b6d28be2` 变为 `071c70a28fa3f4785c2e621c5e0a02659506eb9d26769e0e228de9f2312d430a`。
- 新进程从 checkpoint-2 恢复 adapter，tokenizer 将测试输入编码为 ID 151745；input embedding 有 151936 行。
- 新进程 CUDA 前向 logits shape 为 `[1, 5, 151936]`，全部有限，最大绝对值约 18.1753；greedy generation 返回 8 个 token。
- runtime 报告：探针位置为 `device`，fallback 计数前后均为 0；硬件为 RTX 4090。

## 可复核产物

服务器任务根目录：`/home/xinshen/_state/jittor-ms-swift-cuda-20261102/tasks/CUDA-23`。

- 训练作业：Slurm job `152671`；日志：`output/152671` 下 `runtime-sft.json`、`train/v0-20261104-004738/logging.jsonl` 与 `checkpoint-1/2`。
- embedding 审计：`output/152671/embedding-audit.json`。
- reload 作业：Slurm job `152780`；日志：任务私有下游镜像根目录 `slurm-152780.out`。
- reload 结果：`output/152671/reload-audit.json`、`runtime-reload.json`。
- 该验证未修改 Jittor core 或共享环境，未推送仓库，也未创建 PR。
