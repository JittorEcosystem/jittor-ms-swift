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
