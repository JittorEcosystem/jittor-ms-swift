# B 组 InternVL2-2B 视觉模板官方原例

固定上游 [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)，仅 [`tests/test_align/test_template/test_vision.py::test_internvl2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)。

独立原生 PyTorch 与 Jittor 修复分支各在一张实际 RTX 4090 上完成原官方 pytest，JUnit 各 1 通过、0 失败、0 错误、0 跳过。原 InternVL2-2B 权重、猫图、四次推理流程与 `response == response2` 断言保留；Jittor 执行到视觉推理和原断言。模型权重 SHA-256 `c57c830f03c9141b77b70f84735a0473458a0ebf99250515b0962f20cd9fa3dc`，猫图 SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`。

Jittor 原例使用修复分支 `bd6b49d7608a040fc6dd190f43edddb8d369cfdd`：对依赖 timm 的 eager `torch.jit._overload_method` 导入、dense grouped-query attention、以及 BF16 checkpoint 加载前的 Conv2d 构造 dtype 进行兼容修复。实际加载的 Jittor core SHA-256 为 `58d4bf33a25ef76833f34d2b761a25d0377ee4f3a474170261a0497ac2c16a01`。对应最小兼容补丁在 [个人兼容分支 PR](https://github.com/King-Wood-Shen/jittor/pull/1) 审核中；当前公共 Jittor `main` 尚不含 `compat/torch`，本记录不表示默认安装已支持该原例，也不主张 TorchScript overload 编译。

L1 为原例限定通过。原函数只断言同侧再次生成的回答相等，没有跨后端逐张量/logits 数值断言；不据原例通过声称张量 L2 对齐。原例没有训练/恢复或性能阈值，L3/L4 依源码不适用，不计通过。原始 JUnit、运行时设备与 loaded core 回执、旧失败留存于仓外；不作速度或显存优势声明。
