# D 组 Qwen2-VL bnb 导出：官方 CUDA 原节点

固定上游：[MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，范围仅为 [`tests/export/test_quant.py::test_vlm_bnb_quant`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py)。[验证记录](../../docs/validation-d-export-vlm-bnb-original-20261206.md)列明各验收层次。

完整的固定 Qwen2-VL-7B-Instruct 五片权重经逐片 SHA256 校验后，在 cscg-qh06/s2 的一张 NVIDIA RTX 4090 上运行原测试。Job 243388 的数字 Step 243388.0 完成 bnb NF4 四位导出；原 `pytest` 结果为 1 通过、0 失败、0 跳过，退出码 0。量化输出含两片 safetensors。原测试源码与断言未改，私有运行环境补齐 `qwen-vl-utils 0.0.14` 和 PyAV 12.3.0；首次环境缺项失败保留在原始记录中。

这构成该官方节点的 CUDA 导出功能 L1 通过。原测试中的推理调用已注释；独立 Jittor 侧、任务质量 L2 与同步性能均无通过记录。500 毫秒采样得到的 8,424 MiB 显存峰值只是下界。原始日志、模型与输出留在仓外，接受记录 SHA256 为 `ab1cfa2835c2b9db3ad21984b1d30c1194fbc7533f8e899b0811778f158a2d7a`。
