# InternVL2 分类原例：完整训练恢复

固定 MS-Swift ff512877 的 `tests/train/test_cls.py::test_mllm` 在单张 RTX 4090 上完成原始 62 次真实参数更新、checkpoint 50/62 和最后 5 条推理。Native `247237.0` 复用，修复 Jittor `251685.0` 原例 1/1 通过，fallback 为 0。337 个状态逐步同步到 62，337/337 份适配器在两个 checkpoint 间变化。

这关闭了旧 `248883.0` 的 step-25 停滞；只有固定运行条件下的 L1/L3，通过事实不替代 L2、L4、当前默认依赖或完整结构门禁。结构套件仍有 6 项失败。范围、前后因果对照、具体源提交及全部哈希见[支持证据](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md)与[机器记录](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.json)。
