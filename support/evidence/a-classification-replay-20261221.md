# 分类首批 CUDA 对照 / First-batch CUDA classification checks

上游与两组测试均固定在 `ff512877`。以下为单张 RTX 4090 的阶段性结果，两例的完整训练 L2 均待验证。

Both checks used upstream `ff512877` on one RTX 4090 each. Full training L2 remains open for both tests.

## InternVL2-1B

`tests/train/test_cls.py::test_mllm` 使用相同首批输入、原生的 337 份初值与 eager 注意力。候选使用 Jittor `9f69f51bf`，启用低精度 log-softmax、按 warp 归约的 softmax 反向和分组注意力梯度归约。286942.0 在 cscg-qh04 的 2 号卡运行 16 分 32 秒。损失为 0.9850921630859375，与 280332.0 一致。337 份梯度的 4,400,896 个值全部匹配，70 处前反向张量也与 285988.0 一致。后端回退为零，观测止于首次优化器更新之前。

The replay of `tests/train/test_cls.py::test_mllm` shared the first batch, 337 native initial tensors and eager attention. Jittor `9f69f51bf` enabled low-precision log-softmax, warp reduction in softmax backward and ordered grouped-head gradient accumulation. Step 286942.0 took 16 min 32 s on cscg-qh04 GPU 2. Loss matched 280332.0 at 0.9850921630859375. All 4,400,896 values in 337 gradients matched, as did 70 forward and backward tensors against 285988.0. There were no backend fallbacks. Capture stopped before the first optimizer update.

## ModernBERT

`tests/train/test_cls.py::test_bert` 使用 Jittor `48f74707e` 的可选无偏置 LayerNorm 训练路径。286948.0 在 cscg-qh04 的 7 号卡运行 12 分 41 秒，三项 CUDA 回归通过，后端回退为零。对照 285241.0，嵌入归一化和首层 QKV 投影的输入与输出均一致。230 处中仍有 226 处不同，首差为第 0 层注意力输出投影的输入。

Step 286948.0 used the optional bias-free LayerNorm training path in Jittor `48f74707e` for `tests/train/test_cls.py::test_bert`. It ran for 12 min 41 s on cscg-qh04 GPU 7 and passed three CUDA regression cases with zero backend fallbacks. Embedding normalization and the first QKV projection matched 285241.0 at both input and output. Of 230 observations, 226 still differed, starting at the input to the layer 0 attention output projection.

## 摘要 / SHA-256

- 286942.0 report.json `096edf59aee61842f8c9ce1fd0ba20f53cc34905172c976c436893a7b42e005e`
- 286942.0 candidate.log `a523144bec73f91752ffd1fb3139d4b88683fb9833a4ea622acee9bca49c84ab`
- 286948.0 report.json `b2471b6d46b8b0766ce5581b5260c23be3589791db0beb7babae62383645687a`
- 286948.0 regression.log `ea283d30846830c2deb1d4506296f69b51120850c391cb80d630efdbd69ef243`
- 285241.0 report.json `5a5c3a42cb53d0d0aed776ce20257dabae3ad776e12c0510b909bbf60db9580d`
