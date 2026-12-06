# D 组 Qwen2-VL CLI 原例验证边界

固定源码：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_main.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py)。[支持证据](../support/evidence/d-infer-cli-qwen2vl-original-20261207.md)保持同一范围。

| 原节点 | 真实执行 | 有效范围 |
|---|---|---|
| `test_cli_jinja` | Job `243440.0`，cscg-qh06/s2，1 张 RTX 4090，`cpu8,mem64G,gpu1`，`1 passed, 1 warning in 14.27s`，Slurm `COMPLETED 0:0` | 明确 Jinja 模板；冻结 `Hello` 后有非空回复，随后 `exit` |
| `test_cli` | Job `243442.0`，cscg-qh06/s2，1 张 RTX 4090，`cpu8,mem64G,gpu1`，`1 passed, 1 warning in 10.75s`，Slurm `COMPLETED 0:0` | 默认 Swift 模板；相同冻结交互后有非空回复 |

两条使用固定 Qwen2-VL-7B-Instruct 五片权重、Transformers 私有 fixture 桥及 SHA256 为 `57f97677b26e9f0cffd4654296f0da92284dfc17cf2d07cde6d1a925ce644781` 的 `Hello`/`exit` 输入。两个节点实际设备 UUID 分别为 `GPU-6fd1a026-ac64-eea5-bf24-8f267ef29efa` 和 `GPU-c7472e09-955b-7640-6cfd-b308890d9721`。各自 500 毫秒进程树显存采样峰值为 16,310 MiB；不等于完整瞬态峰值。

原测试无显式数值断言，故只接受真实生成所支持的文本单轮 CUDA 功能 L1。图像、数据集、独立 Jittor 对照、质量 L2 与性能 L4 未验收；训练恢复 L3 不适用。仓外接受记录 SHA256 为 `d13e68c54c13147f32c6f7bdbf9f37caa6a8942eb3496d07a9d623e09240c89c`。
