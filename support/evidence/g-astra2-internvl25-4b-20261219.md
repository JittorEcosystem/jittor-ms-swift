# InternVL2_5-4B 图像问答 · 限定配置 CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`OpenGVLab/InternVL2_5-4B` · ModelScope `36c3b89d3cc5fb8d1187ff316e79c17cd56d3376` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `278789.0` | cscg-qh04 · 1 × RTX 4090 | 17.849 | `29e20a75a987dcbc04d2aac433459ff8192c6e51f95b49eeaa220231e3abcaf1` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `278808.0` | cscg-qh04 · 1 × RTX 4090 | 310.481 | `ecde851e597b595019a56be53b07274c0928f9436b95128050f8bbb317898840` |

两端各通过 1 项，错误、失败和跳过均为 0。原始用例先执行 Swift，再执行 LMDeploy pipeline，保留原图、提示词、64 token 上限和回复逐字相等断言。pytest 设置阶段注入脚本入口才导入的三个 Swift 名称。两端校验同一份含 17 个文件的模型清单。

候选端使用 LMDeploy 0.7.1 和私有视觉加载器。加载器按分片索引核对权重，每次加载检查 346 个视觉参数的形状、类型和 CUDA 位置。异步异常由队列传回调用端。文本由 TurboMind 生成。最终两次 extract_feature 的 Jittor FP16 输入 [5,3,448,448] 和输出 [5,256,2048] 均记录设备存储、设备号 0 和 DLPack (2,0)。532 份源码摘要不变，运行前后及两次观察的回退计数均为 0。显存采样最大值为原生 21480、候选 22298 MiB，短时峰值可能遗漏。

原例验证了各环境内部回复相等。另对 Swift 的 `_infer_image` 做跨端核对，复用原生 `278789.0`，候选 `282575.0` 仅采集这一路。两次均在 cscg-qh04 使用单张 RTX 4090。1,332 个输入 ID、图像区间 `[41, 1321)` 和 TurboMind 返回的 63 个词元 ID 逐项相同。候选视觉计算的回退计数为 0。两端视觉嵌入转为 FP32 后形状均为 `[1280, 2048]`，SHA-256 不同。详见[对照摘要](g-astra2-internvl25-4b-20261219.json)。

跨框架数值、质量、默认安装和纯 Jittor 文本生成未验收。执行凭证 SHA-256 `7b794d50d1535a717b150eacb0f85ada2ab6abbaac98f3c55d7be73eb994b624`，视觉记录 SHA-256 `c3df38c8253c6920b7d65d1b137ec07abbf9b8cbbce0e4e74aea7817e709508b`。

## 视觉路径独立复核

原生 `282673.0` 与候选 `287249.0` 各使用一张 RTX 4090。候选在隔离环境使用 cuDNN 9.1，并显式选择和原生相同的 eager 注意力。此前对 Jittor Var 的拦截没有命中模型调用。隔离探针改在模型实际调用的张量 softmax 处执行 CUDA 行归约，输入和输出为 FP16，累加为 FP32。24 层均命中，回退计数为零。该配置只用于诊断，默认运行路径未变。

346 份参数和缓冲区记录一致。13 个检查点中，从像素到首个视觉块输出的 11 处逐值一致。投影和展平后的特征记录的是同一批值。最终 2,621,440 个值中 88,929 个不完全相等，最大绝对差 0.0078125，无一超过 `0.01 + 0.01 × |原生值|`。这项检查单独不构成生成质量或性能验收。

FP32 SHA-256 · 282673.0 `0babb2373b816ab7e0eb8ff7c680fa416dde7b7c89f636f1479d2911624d50fd` · 287249.0 `7245232e1402bf0256c38fc4a6d76002a9a979aaee12758adffed79602ed916f`
