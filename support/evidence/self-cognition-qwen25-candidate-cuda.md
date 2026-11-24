# Qwen2.5 self-cognition: candidate CUDA evidence / 自我认知候选版 CUDA 证据

## Scope / 验收范围

All four entrypoints in the [fixed Swift example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition) completed on the [candidate Jittor and compat source](https://github.com/King-Wood-Shen/jittor/commit/7d190460a2478021982584d8d8989b68ad178f30). The evidence covers workflow completion, multi-step LoRA updates, checkpoint reload and representative answer semantics. It does not assign a parameter-level cross-framework L2 rating.

四个官方入口在候选版通过。范围包括工作流、多步 LoRA 更新、checkpoint 重载和代表性问答语义。跨框架参数级 L2 未评级，集成仓当前默认依赖及支持状态仍以主分支为准。

## Fixed sources and configuration / 固定来源与配置

| Item / 项目 | Value / 值 |
| --- | --- |
| Swift | `modelscope/ms-swift@ff5128777dd3dc5538f1a95fbcc29442c327d7d2` |
| Jittor and compat / 候选版 | `7d190460a2478021982584d8d8989b68ad178f30` |
| Model / 模型 | `Qwen/Qwen2.5-3B-Instruct` |
| GPU / 硬件 | 1 × NVIDIA GeForce RTX 4090 per step / 每个 Step 串行使用单卡 |
| Native reference / 原生对照 | PyTorch `2.11.0+cu130`, CUDA 13.0, fixed Swift source above |
| Shared CLI parameters / CLI 参数 | BF16, LoRA rank 8, alpha 32, seed and data seed 42, batch size 1, gradient accumulation 16, learning rate 1e-4, sequence length 2048, one epoch |
| CLI dataset selections / CLI 数据集 | `AI-ModelScope/alpaca-gpt4-data-zh#500`, `AI-ModelScope/alpaca-gpt4-data-en#500`, `swift/self-cognition#500` |

## Actual runs / 实际执行

| Official entry / 官方入口 | Jittor Slurm step | Exit / 退出码 | Verified result / 结果 |
| --- | --- | --- | --- |
| `sft.sh` | `200266.0` | `0:0` | 94 steps, 252 finite nonzero LoRA B tensors at the final checkpoint / 94 步，最终 checkpoint 有 252 个有限非零 LoRA B 张量 |
| `infer.sh` | `200279.0` | `0:0` | Reloaded the CLI-trained adapter and verified identity and developer semantics / 重载 CLI adapter，核对“小黄 / 魔搭”语义 |
| `self-cognition-sft.ipynb` | `200277.0` | `0:0` | 94 steps, 252 finite nonzero LoRA B tensors at the final checkpoint / 94 步，最终 checkpoint 有 252 个有限非零 LoRA B 张量 |
| `infer.ipynb` | `200279.1` | `0:0` | Reloaded the Notebook-trained adapter and completed the identity and insomnia prompts / 重载 Notebook adapter，完成身份及失眠问答 |

Both training runs recorded 19 finite positive gradient norms and different adapter SHA-256 values at step 50 and step 94. Each inference entry loaded the corresponding final adapter. In an earlier run, the process completed 94 steps while the logged gradient norms stayed zero and the retained adapter hashes matched. That run remains a rejected training result.

两条训练各记录了 19 次有限正梯度范数，第 50 步与第 94 步的 adapter 哈希不同，推理分别加载对应的最终 adapter。旧轮也曾跑完 94 步，但梯度为零且权重哈希相同，保留为训练未验收的反例。

## Independent CUDA comparison / 独立 CUDA 对照

Native PyTorch step `200374.0` ran all four entries. Their exit codes were zero. The training loss is a descriptive comparison; no threshold is asserted for parameter-level numerical equivalence.

原生 PyTorch 步骤 `200374.0` 执行四个入口，均退出 0。最终训练损失用于描述性比较，未据此判定参数级数值等价。

| Training entry / 训练入口 | Jittor final loss | Native PyTorch final loss |
| --- | ---: | ---: |
| `sft.sh` | 1.22878554 | 1.22414952 |
| `self-cognition-sft.ipynb` | 1.21994487 | 1.21626108 |

## Receipt fingerprints / 回执指纹

| Receipt / 回执 | SHA-256 |
| --- | --- |
| Jittor four-entry CUDA summary / 四入口 CUDA 汇总 | `24debc8e035b95b485bd0e394735435dcef2c57b55438bac163a18b207b93542` |
| Independent native CUDA comparison / 独立原生 CUDA 对照 | `b49023d5c89bcc145212bd3f4d99f0aec8afaf64ae4d38762bb66b9cfdf57b3e` |
| CLI training / CLI 训练 | `17f27dec737d762dc398c8e621ad040b517600d67d0faeacc46266adcb2347c7` |
| CLI inference / CLI 推理 | `9f58f835ed46ea46e5759e16c35e479bfc44b87aaf6ef10e7c1ea366bbdf104e` |
| Notebook training / Notebook 训练 | `20336266257d1f204123d7cf949edf37c0b90d5e846ddb068dd2a8f7ba24169c` |
| Notebook inference / Notebook 推理 | `43da104761c2bc71debf644fe5e4f0370b9a99db62d35698eea56c2aa5f5495c` |
