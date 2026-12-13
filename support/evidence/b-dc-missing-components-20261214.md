# DC 限定组件原测试补验

固定 MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 B131 责任范围不变。本记录是框架组件原测试结果，不是新增官方 Swift node 验收。Job `262624` 为 COMPLETED，耗时 10分56秒；下面全部 9 项均在 Step `262624.0`、1 张 RTX 4090 上通过，原 JUnit 为 9 passed、0 skipped、0 failures、0 errors。每组执行后 backend fallback 计数为 0。

| 原测试组 | 原 JUnit | 适用范围 |
|---|---|---|
| Torch 兼容构造与图像边界 | 6 passed / 0 skipped | LayerNorm 构造 dtype 3 项、图像抗锯齿 2 项、CUDA 上下文中的 host 图像解码／设备字节拒绝 1 项。 |
| 原生 Jittor LayerNorm | 2 passed / 0 skipped | TorchFacade 未激活、torch 未加载；BF16 重复性及极值输入的既有双精度算术路径。不是独立 PyTorch 对拍。 |
| FA2 BF16 head64 前后向 | 1 passed / 0 skipped | 原 `[1,2,8,64]` 输入、SDPA 输出和 Q/K/V 梯度，对照原测试独立 NumPy 参考，保持 `atol=.03, rtol=.03`、hits≥1、misses为空。 |

候选是未发布私有整合 tree `dc1870a50a69fe6df7e55cf8f96c2f7135e41aeb`，实际 core SHA256 为 `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`，不是可安装 commit。5 份原测试文件 SHA、精确 node ID、原 JUnit／日志／衍生回执 SHA 和源码准入证据均列于[结构化证据](b-dc-missing-components-20261214.json)。原断言未修改。

原生 Jittor LayerNorm 重复性测试覆盖 4 种尺寸、tensor／scalar affine 和每配置 4 次运行，对照独立 NumPy FP64 参考，原容差 `.01/.01`；极值测试保持有限 BF16 输出及原容差。测试名中的 double fallback 指既有数值算术路径，不能与 backend fallback 计数混同。

FA2 原测试的显式 SRC 路由优先于 MODULE，实际从当前源码重新编译后通过，原 pytest 耗时 532.903 秒；不是旧 ELF 复用或性能 L4。编译缓存 tar 的完整成员审计未找到普通 `torch_extensions`／metadata／shared_objects 成员。因此本记录仅声明原测试通过，**不声明当前运行 ELF 或构建 metadata 已保全，也不认证缓存重用**；运行 ELF 与 bridge 未保全；后续同节点分配的归档 Step `262663.0` 未能看到原运行构建目录，未恢复这些资产，不保证恢复。今后若重新构建，必须在原分配结束前归档运行资产。该项不是 PyTorch 外部 flash_attn 验收，也不扩展为其他 head、dtype、全部内核 strict 策略或整模型训练。

| 精确原 node ID |
|---|
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_default_dtype_and_independent_forward` |
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_explicit_dtype_overrides_default` |
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_checkpoint_copy_keeps_bf16_parameters` |
| `compat/tests/torch/test_image_antialias_cuda_contract.py::test_interpolate_bilinear_antialias_keeps_edge_contributions` |
| `compat/tests/torch/test_image_antialias_cuda_contract.py::test_torchvision_functional_resize_uint8_antialias` |
| `compat/tests/torch/test_torchvision_image_io.py::TestTorchvisionImageIO::test_cuda_context_keeps_host_decode_and_rejects_device_bytes` |
| `tests/backends/cuda/test_layer_norm_inference.py::TestLayerNormInference::test_bfloat16_functional_inference_is_repeatable` |
| `tests/backends/cuda/test_layer_norm_inference.py::TestLayerNormInference::test_bfloat16_affine_extremes_preserve_double_fallback` |
| `compat/tests/torch/test_torch_compat_attention.py::TestSDPA::test_sdpa_native_flash_attn_backward_hdim64_bf16_cuda` |

35 个归档成员由执行方完成两次逐文件 SHA 读取；本地独立复核其中 25 份已回收原件，未宣称完整镜像。归档清单 SHA256 为 `7f9f84426c59a3b34fcb6a44636acfceed912a17168b809a5fb4558a3b6af90c`。原日志、缓存与构建资产保留在仓外。本次不新增 L1/L2/L3/L4、完整节点或源码库存计数；默认依赖、默认安装未认证状态、stock baseline blocked 状态及既有失败边界均不变。没有新增公共产品改动，也不认证整个 DC tree／core 可发布。
