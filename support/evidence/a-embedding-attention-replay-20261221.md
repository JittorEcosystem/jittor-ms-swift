# CUDA 分段验证 / CUDA component checks

以下两项均使用上游 `ff512877` 的首微批归档。两项完整训练的 L2 仍待验证。

Both checks used first-microbatch archives from upstream `ff512877`. Full training L2 remains open for both tests.

## Qwen3 Embedding

`tests/train/test_embedding.py::test_embedding` 的 InfoNCE 回放使用 8 × 1,024 个冻结嵌入值和原标签。原生参考取自 287017.0 在 cscg-qh10 单张 RTX 4090 生成的归档。该步随后在旧候选比较时失败。287158.0 对齐了损失，文档梯度仍有 1,523 个值不同。Jittor `2a1c5e999` 启用短行交叉熵和短矩阵右操作数梯度的顺序融合乘加。287213.0 在 cscg-qh04 单张 RTX 4090 运行 509 秒，三项回归均通过。查询、文档、两组相似度、缩放损失和 8,192 个输入梯度值均逐值一致，缩放损失为 0.008503853343427181，无后端回退。

The InfoNCE replay used the original labels and 8 × 1,024 frozen embedding values. The native archive came from step 287017.0 on one RTX 4090 on cscg-qh10. That step subsequently failed during comparison with an earlier candidate. Step 287158.0 matched loss but differed at 1,523 document gradient values. Jittor `2a1c5e999` enabled short-row cross entropy and ordered fused multiply-add for the right operand gradient of short matrix products. Step 287213.0 ran for 509 seconds on one RTX 4090 on cscg-qh04 and passed three regression tests. Queries, documents, both similarity matrices, scaled loss and all 8,192 input gradient values matched exactly without backend fallback. Scaled loss was 0.008503853343427181.

## ModernBERT

`tests/train/test_cls.py::test_bert` 的 287192.0 在 cscg-qh04 单张 RTX 4090 运行 577 秒。两个后端分别复现 285241.0 和 286948.0 的第 0 层输出投影输入。旋转位置正余弦、Q、K、V 和掩码逐值相同。注意力输出 82,944 个 FP16 值有 5 处差异，最大绝对差为 0.00048828125，零值位置一致。

Step 287192.0 ran for 577 seconds on one RTX 4090 on cscg-qh04. Both backends reproduced their respective layer 0 output projection inputs from 285241.0 and 286948.0. Rotary sine and cosine, Q, K, V and the mask matched exactly. Five of 82,944 FP16 attention outputs differed. Maximum absolute error was 0.00048828125 and zero positions matched.

## SHA-256

- InfoNCE native and candidate arrays `5a203e3c7750f4d46580a544dcd96460e6d135f2faa845eaa3a2e73bce3e2678`
- 287017.0 native.json `8330c180f988294d598457aa0e6063c1bae59d181a591fb2df344518ba173263`
- 287213.0 candidate.json `dc959ae76f174bcc1f31cfbcb74d411ff581ca81a298ac5aec601106dd048e06`
- 287213.0 regression.log `c62b636c2119c1a79bd0358e98342fcb8c3f1e37580575b97cb7cdc4ef7041d6`
- 287192.0 native.json `d0831a7529fdf30336b78d768d15b4d5bec223a31d9270bb3a27d1cf42bc606e`
- 287192.0 candidate.json `84425901b6b3849db1d04547f6d8e62ebf3bb0941783ef26d81b34287b676a3f`
