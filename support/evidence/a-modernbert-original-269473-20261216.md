# ModernBERT Jittor 原例 L1/L3 验收

`tests/train/test_cls.py::test_bert` 在 Step 269473.0 使用 qh04 的 1 张 RTX 4090 完成。原 Pytest 通过，零跳过。复用 Native 263929.0 的原例证据。

Jittor 以 SDPA、FP32 参数和 FP16 AMP 执行 990 个微步、248 次 Trainer 更新。实际 Adam 更新 244.0 次，AMP 跳过 4.0 次。5 份 checkpoint 均完整读回，最后的 checkpoint 在 CUDA 上执行了原例的 20 条推理。框架 fallback 为 0。

运行时为固定 CUDA 源码 9896a644 加托管 FlashAttention 配置补丁。该作业设置 `JITTOR_TORCH_DISABLE_FLASH_ATTN=1`，同时省略 Jittor 提供的 FlashAttention 包与发行元数据，ModernBERT 随原配置选择 SDPA。默认部署行为由部署测试核验。

原例 L1/L3 已验收。L2 和适用 L4 仍待单独验收。参见[证据](a-modernbert-original-269473-20261216.json)和[配置补丁](a-modernbert-original-269473-20261216.patch)。
