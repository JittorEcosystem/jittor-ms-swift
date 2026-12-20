# DeepSeek-VL 的 LMDeploy 图像问答 · CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`deepseek-ai/deepseek-vl-1.3b-chat` · ModelScope `ae7bb9b86f42d36582504dda6b123b7f7c80cbbc` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275662.0` | qh04 · 1 × RTX 4090 | 12.316 | `0ef7d563716f98e237bd800629ed5f4be02a2f8181a2098469a380aeedc260a8` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/b386c9923534a2504f23f39eb1b4d6530dc5c08b) · `275598.0` | qh04 · 1 × RTX 4090 | 145.630 | `9d60858adf79c4c86d3dcdfa9cb165f7f6a0f18e83a85afbc0a0b01cdf52cf6f` |

两端各通过 1 项，失败、错误和跳过均为 0。各自比较 Swift 与 LMDeploy 0.7.1 pipeline 的回答，保留原图、提示词、64 个生成 token 上限和逐字相等断言。pytest 设置阶段只补入原文件在主程序入口导入的三个 Swift 名称。离线目录保留模型原名，按原模板匹配。原生端使用 Transformers 4.48.3，候选端使用 4.56.2。

候选端的两次视觉编码与投影均由 Jittor 在 `cuda:0` 上执行。每次输入为 FP16 的 `[1,3,384,384]`，编码和投影输出分别为 FP32 的 `[1,576,1024]`、`[1,576,2048]`。四次观察和运行前后回退计数均为 0，532 份 Swift 源码摘要不变。采样峰值 21,042 MiB。文本生成由 TurboMind 执行。原例只比较各环境内的两条路径，未验证跨环境数值、答案质量、性能或默认安装。

两端的私有 LMDeploy 副本兼容空 architectures 字段，GEMM 启动调优限制为 `seq=512`。候选仅在加载 TurboMind 时设置 `RTLD_DEEPBIND`，并将异步生产端异常传给调用方。保留失败记录。空权重重建 `275476.0` 和 PIL 缩放 `275499.0` 分别由个人分支 `fa5de0516`、`b386c9923` 修复。管线等待超时 `275526.0` 经 `275563.0` 定位为离线目录丢失模型名导致模板匹配失败。旧原生记录 `254804.0` 含额外 top_p 设置，本次使用原版 `275662.0`。

运行回执 SHA-256 `51c306b78f16c3f6ddfb7ce35ba48eba0347ed2538d490dcaff6eaba3e7ee5a4`，视觉记录 SHA-256 `8e5280331a0cab9e466aad793024ac31a9498b2add0753a84e96319f2cb977d7`。

## 同卡图像问答对照

保留上面的 L1。2026-12-19 在 qh04 同一张 RTX 4090 上，原生 `278161.0` 和候选 `278162.0` 各调用一次原版 `_infer_image`。沿用上面的模型版本、图像、提示词及两个运行环境。两次 Step 均正常退出，候选运行前后与两次视觉观察的回退计数均为零。

[原始数组和输出的摘要及差值](g-astra2-deepseek-vl-20261219.json)显示，像素和 625 个输入 ID 相同。TurboMind 最终返回的 ID 数组长度均为 65，逐项相同。该长度按引擎底层返回值记录，官方请求仍为 `max_tokens=64`。回答的 298 个字符完全一致。

把两端视觉张量转为 FP32 后逐元素比较，编码和投影的最大绝对差分别为 1.617798 和 0.757661，平均绝对差分别为 0.005325 和 0.005997。本次未预设中间张量容差，也未逐一核对全部参数和缓冲区。仅记录输出一致性，L2 与完整验收计数不变。

## 修复后的视觉分支对照

2026-12-21，候选 `283191.0` 复用 `278161.0` 的像素，在另一张 RTX 4090 上运行视觉编码器和投影层。使用 cuDNN 9.1.0.70 和个人分支的 FP16 LayerNorm、线性层及 [FlashAttention 分块修复](https://github.com/King-Wood-Shen/jittor/commit/3a9e0f5237b59965a3b8f099300734530f029078)。`283098.0` 编译超时后保留了缓存。补测命中 FlashAttention 24 次，回退 0 次。

[对照记录](g-astra2-deepseek-vl-20261221.json)中，310 个参数与原生 `281673.0` 逐项一致，双方均无缓冲区。两端共同记录的 23 个检查点一致。候选未单独记录首块注意力输出投影的输入。FP16 编码和投影转为 FP32 后，分别有 589,824 和 1,179,648 个值，与 `278161.0` 的对应数组逐字节一致。本次仅验证视觉分支，未检查 TurboMind 权重导入或全词表分数，保留 L1。
