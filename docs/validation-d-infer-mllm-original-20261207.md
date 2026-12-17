# D 组官方 Qwen2-VL 推理验证边界

固定源码：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) 的 [`tests/infer/test_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_mllm.py)。[支持证据](../support/evidence/d-infer-mllm-original-20261207.md)保留同一范围。

| 原节点 | 真实 CUDA 结果 | 范围 |
|---|---|---|
| `test_infer` | Job `243418.0`，cscg-qh06/s2，1 张 RTX 4090，`cpu8,mem64G,gpu1`；`1 passed, 1 warning in 20.12s`，Slurm `COMPLETED 0:0`；文本和图像各一条非空响应，775 输入 token、287 生成 token | 私有 fixture 匹配原直接入口；原 URL 由同字节冻结 PNG 在传输边界提供，网络取图未验证 |
| `test_stream` | Job `243429.0`，cscg-qh06/s2，1 张 RTX 4090，`cpu8,mem64G,gpu1`；`1 passed, 3 warnings in 26.39s`，Slurm `COMPLETED 0:0`；两次消费文本流，各生成 217 token | 原函数只遍历第一个文本生成器；图像生成器未消费，出现未等待协程警告 |

首次 `test_infer` Job `243408.0` 的文本请求已生成，图像请求因节点代理 `127.0.0.1:18790` 连接被拒而失败。后续私有传输适配仅对原 URL 返回事先获取的 813,102 字节 PNG，SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`；原函数、请求 URL 与断言未改。两次通过分别在实际设备 UUID `GPU-3250e799-714f-2b11-3dab-5200f92d28f9` 与 `GPU-6fd1a026-ac64-eea5-bf24-8f267ef29efa` 上完成。500 毫秒进程树显存采样峰值分别为 16,878 与 16,452 MiB，仅为短暂峰值的下界。

固定模型版本 `ddf2be4f398218a8bd809b0d73c4bbe193c48f9e` 的五片权重已逐片校验。这里只接受两个节点各自实际执行到的 CUDA 功能 L1。原测试没有独立质量参考；Jittor 对照、质量 L2、性能 L4 均开放，训练恢复 L3 不适用。仓外接受记录 SHA256 为 `3b3673870e4291f4833ab83361e3cff2c6d9adb07db7bfeca0a9e9fe7d319b0b`。
