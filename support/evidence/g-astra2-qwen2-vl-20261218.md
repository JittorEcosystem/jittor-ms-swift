# Qwen2-VL 的 LMDeploy 图像问答 · CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`Qwen/Qwen2-VL-2B-Instruct` · ModelScope `210a052ed448fdc2886cde305b80c9c8b8cbfcd0` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275892.0` | qh04 · 1 × RTX 4090 | 18.270 | `58388f1df91febed67e4e015c4ab64d7bb92812c657a864e3c01238018dd297b` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/fd634e62eb3d000a5c73c5a98fd160035b392e1a) · `275807.0` | qh04 · 1 × RTX 4090 | 517.294 | `f6543a062108158f149cdbc08f27927ffed3cbe322a37ee1e89d5243cca1e69f` |

两端均执行原版文件，保留先 pipeline 后 Swift 的调用顺序、原图、提示词、64 个生成 token 上限和逐字相等断言。pytest 设置阶段补入脚本入口才导入的三个 Swift 名称。模型 15 个文件经摘要校验。两端各 1 通过，失败、错误和跳过均为 0。退出时各有 4 条异步任务尚未结束的警告。旧原生 `253711.0` 额外关闭了管线，本次采用 `275892.0`。

LMDeploy 0.7.1 两端均以 eager 模式运行其 PyTorch 引擎。原生使用 Transformers 4.48.3，候选使用 4.56.2。候选以 Jittor 实现 Torch 接口，使用 Jittor 的 Triton 3.1 编译执行接口。两次视觉前向均在 `cuda:0` 使用 Jittor BF16 张量，输入 `[2916,1176]`，输出 `[729,1536]`。记录 152 次模型前向返回。运行前后和视觉观察点的回退计数均为 0，532 份 Swift 源码摘要不变。原生和候选采样峰值分别为 22080 和 21480 MiB。

保留依赖缺失 `275485.0`、队列等待 `275521.0` 和模板失败 `275564.0`。补齐 qwen_vl_utils 0.0.11，保留原模型名，私有副本延迟多进程注解求值，在 eager 模式跳过图池初始化并向调用方转交生产端异常。`275604.0` 暴露单图重复后丢失张量接口，`275688.0` 复现并验证个人修复 `fd634e62e`，随后遇到二维旋转编码内核问题。`275751.0` 已验证原 CUDA 内核，模型阶段 380 秒超时。`275807.0` 将外层模型时限调至 840 秒，含冷编译总时长 16 分 03 秒。仅验证各端内两路回答相等，未核定跨端数值、答案质量、性能或默认安装。

运行回执 SHA-256 `5e869e99ac044ac2519dbf235a2e0618324b7ec395cbfcef3b60ff9fb93380d8`，视觉记录 SHA-256 `1f841d69b64c109234a4f0267d9bec3b641e0090e65dbfa9c4cd37100df3eb0f`。
