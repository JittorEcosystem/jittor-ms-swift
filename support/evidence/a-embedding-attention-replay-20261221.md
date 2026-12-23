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

## Qwen3 Embedding 首次更新前的梯度 / Gradients before the first update

在上游 `ff512877` 的 `test_embedding` 中，287234.0 使用 Jittor `2a1c5e999`、BF16 和 FlashAttention 2，在 cscg-qh10 单张 RTX 4090 上耗时 1,582 秒。原生参考取自 cscg-qh04 单卡 279431.0 在取消前完整保存的四个微批。初始适配器和批输入已核对。四次损失及每次累积的 392 份梯度全部逐值一致，四对梯度归档的 SHA-256 分别相同，无后端回退。观测止于首次更新前，尚未覆盖全部 110 次更新。

For upstream `ff512877` test `test_embedding`, step 287234.0 used Jittor `2a1c5e999`, BF16 and FlashAttention 2 on one RTX 4090 on cscg-qh10 for 1,582 seconds. The native reference comprises four complete microbatches saved on one GPU on cscg-qh04 before step 279431.0 was cancelled. The initial adapter and batch inputs were verified. All four losses and all 392 accumulated gradient tensors at each boundary matched exactly. Each pair of gradient archives had identical SHA-256 digests. There were no backend fallbacks. Capture stopped before the first of 110 updates.

- 279431.0 native.json SHA-256 `8e22a6edd7a4457311e0af7ec95b8ea979e3a5d35fdba809e9ac1f4ff22858fa`
- 287234.0 candidate.json SHA-256 `1d5dfa117edf79d91d077a30ec682a5500cde0e9035caaa9a62e34391fb52b47`
- 287234.0 compare1026.json SHA-256 `5dddbbacd311f0140796f131da1a646c821be1c11fb16657103c796316a3de68`

## 第 38 微批归一化 / Normalization on microbatch 38

在 8 × 1024 的 BF16 输入上，[ea18bbf9d](https://github.com/King-Wood-Shen/jittor/commit/ea18bbf9df3df7fad5b00e346b0e60d60388c6c1) 按行数匹配 CUDA 的归约顺序。以 292262.0 的原生输出为准，292388.0 的九项回归全部通过。独立回放从末层 RMSNorm 到 InfoNCE，八个数组共 892929 个值逐值一致，含损失和反向梯度，零回退。两次均使用 cscg-qh04 上一张 RTX 4090，分别为物理卡 0 和 6，用时 665 秒和 759 秒。完整训练 L2 仍待验证。

For the 8 × 1024 BF16 input, the fix uses the row count to match CUDA reduction order. Step 292388.0 passed nine regression cases. In the isolated replay from the final RMSNorm through InfoNCE, all 892,929 values across eight arrays matched native step 292262.0 exactly, including the loss and backward gradients. The candidate recorded zero fallbacks. Both steps used one RTX 4090 on cscg-qh04. The native step took 665 seconds on GPU 0 and the candidate step took 759 seconds on GPU 6. Full training L2 remains open.

- NPZ SHA-256 `4d45eb7120657d2cead739cf5cd18ff2a62f95c54216f98c48549271252c6531`

## 第 38 至 40 微批 / Microbatches 38–40

292488.0 从原生第 9 步参数和第 37 微批的累积梯度恢复，在 cscg-qh04 的一张 RTX 4090（物理卡 1）上运行 1701 秒。三个损失与原生一致，每批 5046272 个累积梯度值逐值一致，未发生后端回退。第 38、39 批参考 290956.0，第 40 批参考 287319.0。未执行第 10 步更新，完整训练 L2 仍待验证。

Step 292488.0 resumed from native step 9 parameters and accumulated gradients after microbatch 37. It took 1,701 seconds on one RTX 4090 (GPU 1, cscg-qh04). All three losses and all 5,046,272 accumulated gradient values per batch matched exactly, with zero backend fallbacks. The references were 290956.0 for batches 38 and 39 and 287319.0 for batch 40. Update 10 was outside this replay. Full training L2 remains open.

292488.0 · report.json SHA-256 `7a9d3c367ad391fa89bddf13c450676c474f8b9345da3bbde2b18f41676757c0`
