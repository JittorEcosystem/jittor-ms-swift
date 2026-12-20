# test_reranker · CUDA L1

`tests/train/test_embedding.py::test_reranker` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `e55239be19717f3317349ed5552cda0c6b3af55636ddfcdcd9965d0c7df86d93`

`Qwen/Qwen3-Reranker-4B` · `14f36843fc02cea94c1e0c59b6ae0ab1f9b9ebe2` · `MTEB/scidocs-reranking#10000`

两端均完成 601 步，保留原始数据拆分、每 10 步评估、最大长度 4096、批量 2 和梯度累积 8。两端核验相同的 18 份模型文件和两个数据分片。

末次评估按损失、MRR、nDCG 顺序列出。两端均启用 FlashAttention，候选进程已加载原生扩展。

- PyTorch 2.11.0+cu130 · FlashAttention 2.8.3 · 0.11767989 · 0.9235119 · 0.94237562
- Jittor · 0.12106396 · 0.92607624 · 0.94425888

原始数据集采样量超过可用行数，按原配置重复采样。零卡步骤 277380.1 和 .2 核验第 200、400 步适配器，各有 504 个有限张量，252 个 LoRA B 张量全部非零。277380.3 另存并校验两个检查点的优化器、调度器和随机状态。

零卡步骤 277380.4 归档第 600 和 601 步。四个检查点各六份文件的摘要与训练输出清单一致。候选数据加载器警告涉及单线程预取。

checkpoint-601 · adapter_model.safetensors SHA-256 `bf41414ddfed21a6dacf51058a907b13dea05e2dac114d2483dcc46df738f2f6`

| 框架 | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 277237.0 | cscg-qh11 · 1 × RTX 4090 | 4882.200 | `84b9be1be2928ea60373dae4b1abb52d126b51f70fb09347775ddde86c820567` |
| Jittor 2.0.2 | 277380.0 | cscg-qh06 · 1 × RTX 4090 | 12265.057 | `4b1650e47eff2bda3f8691015c0ff23ef23ed3b3d9bd9bd0ed1cd7b1695ff8c5` |

原始用例在两端各通过一次，无错误、跳过或预期失败。候选 532 份上游源文件在执行前后摘要一致，后端回退计数为零。仅登记功能通过，未验收逐步数值、恢复或性能对齐。

[Jittor 459e89c13](https://github.com/King-Wood-Shen/jittor/commit/459e89c137e82ba0beb811d1e633e97b9b94769b) · official.json SHA-256 `fa590cd86cff1b472d4808e6b409490b0c5c4e61eeb92547f04a64bcabfbeef4`

## CUDA AdamW 检查点读回

`278220.0` 在 cscg-qh04 使用单张 RTX 4090（物理卡 3），两项重排合计耗时 7 分 47 秒。`278178.0` 和 `278180.0` 读回的动量留在 CPU，五元素复现 `278193.0` 确认了设备偏差。使用 [e158a7fdc](https://github.com/King-Wood-Shen/jittor/commit/e158a7fdc5d2b41a66d54b6744ac2a1f0d968afc) 后，原生 PyTorch 和 Jittor 各自对照同卡和 CPU 来源的状态，在 FP32 和 BF16 下更新到第 201 步后，两种来源得到的参数均一致。

对 `277380.0` 的每份归档核对了 6 个文件哈希，按归档顺序重建 504 个 CUDA 参数并核验形状和值。从 CPU 加载的 1008 个 AdamW 动量均匹配目标设备、类型及预期有限值。步数、调度器轮次及学习率一致，相邻归档间每个参数均有变化，后端回退为零。

LambdaLR 仅用于读取状态。未验证调度公式，未恢复随机数状态或续跑完整训练。维持 L1 计数。

| 步数 | 学习率 | 读回回执 SHA-256 |
|---|---|---|
| 200 | 7.507541123606333e-05, 7.507541123606333e-05 | `ae752572981599e48a99b4662f8c731b1d3cfcc03d7ecb1111418d0670832821` |
| 400 | 2.5151049946307636e-05, 2.5151049946307636e-05 | `edbdf3dabc61d6990e5cd42c5e07448b2f161e6679bc0d5f9ef8b72d8804a844` |
| 600 | 6.831087073166931e-10, 6.831087073166931e-10 | `171f6044f745344498a8e07d2cc56357b4510da32a5de7a8a156f08fbe95d479` |
| 601 | 0.0, 0.0 | `9fc41ccc3c4b30d8f2ae7f660afac4f9e83b84383f385aa856d4284dc54f8d60` |

## CUDA 随机状态恢复和余弦学习率回放

`283186.0` 在 cscg-qh04 使用单张 RTX 4090（物理卡 1），两项重排合计 404 秒，使用 Jittor `e158a7fdc` 和 Transformers 4.56.2。七份归档的文件哈希全部通过。每份归档各恢复两次 Python、NumPy 以及框架的 CPU 和 CUDA 随机状态。读回状态与归档一致，两次 Python、NumPy 采样及 32 个 CUDA 随机值均一致。

对 `277380.0` 的两个参数组，从第 200 步到第 601 步逐步核对无预热、初始学习率 0.0001 的余弦公式，绝对误差均小于 1e-16，区间终点与下一份归档学习率一致。仅推进调度器，未续训模型，后端回退为零。维持 L1 计数。

两项合并回执 SHA-256 `7e8b0f61cdf4cb3bb53a11aeb4131bbc882fe364e722dedace20c71da95eaab6`
