# InternVL2-2B 图像问答 · 限定配置 CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`OpenGVLab/InternVL2-2B` · ModelScope `84186377b073a61444b2dd9caa98f70965cbe4d4` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275890.0` | cscg-qh04 · 1 × RTX 4090 | 14.074 | `5ec415397a08d79d32a285c3d4399fbbb16874b7eaeca47c903e2a6bf1be3281` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `276052.0` | cscg-qh04 · 1 × RTX 4090 | 275.301 | `5c3d86f05f9db5b362c2a135c9cc4e634fdaf64331adeef97e65ee692ca93ab5` |

两端各通过 1 项，错误、失败和跳过均为 0。原始用例先执行 Swift，再执行 LMDeploy pipeline，保留原图、提示词、64 token 上限和回复逐字相等断言。pytest 设置阶段注入脚本入口才导入的三个 Swift 名称。18 个模型文件按 Git 对象或 LFS 摘要核对。

LMDeploy 0.7.1 使用 TurboMind 生成文本。原生 `275848.0` 词表加载失败，改用 SentencePiece 0.1.99。原生 `275866.0` 回复分叉，`275874.0` 定位到系统和用户消息末尾各少一个换行。两端均在私有 InternVL2InternLM2 模板的 eosys 和 eoh 结尾补换行以匹配模型模板。原生两路图像区间均为 [42,1322)，其余文本 token 一致。

候选 `275933.0` 在初始化无存储参数时失败。候选加载器在 no_init_weights 下以 FP16 构造模型，两次加载各核对 346 个视觉参数的名称、形状、类型和 CUDA 设备。`275983.0` 的观察器错误读取原生 Var 的 is_cuda。最终两次 extract_feature 的 Jittor FP16 输入 [5,3,448,448] 和输出 [5,256,2048] 均记录设备存储、设备号 0 和 DLPack (2,0)。532 份源码摘要不变，运行前后及两次观察的回退计数均为 0。显存采样最大值为原生 5578、候选 21502 MiB，短时峰值可能遗漏。

只验证各环境内部回复相等。跨框架数值、质量、默认安装和纯 Jittor 文本生成未验收。执行凭证 SHA-256 `3167e9fe73c4d6345254f33ee24894a2276373235499ceea41ad78a81fd670b9`，视觉记录 SHA-256 `699398f865f5dbce82195e64200e13aaed8942c634641def40b69e80dc1e3b3e`。

## 视觉路径独立复核

原生 `282672.0` 与候选 `287248.0` 各使用一张 RTX 4090。候选在隔离环境使用 cuDNN 9.1，并显式选择和原生相同的 eager 注意力。此前对 Jittor Var 的拦截没有命中模型调用。隔离探针改在模型实际调用的张量 softmax 处执行 CUDA 行归约，输入和输出为 FP16，累加为 FP32。24 层均命中，回退计数为零。该配置只用于诊断，默认运行路径未变。

346 份参数和缓冲区记录一致。13 个检查点中，从像素到首个视觉块输出的 11 处逐值一致。投影和展平后的特征记录的是同一批值。最终 2,621,440 个值中 58,748 个不完全相等，最大绝对差 0.00390625，无一超过 `0.01 + 0.01 × |原生值|`。这项检查单独不构成生成质量或性能验收。

FP32 SHA-256 · 282672.0 `ae4fb0f12a3c0d1e2a42e8d11e57fac46310e91ae3338130b2cd81980c6e1ae7` · 287248.0 `7142d762f97a1f38d5041b9c29d5e4434f026c13daf805604f01600077434f1e`
