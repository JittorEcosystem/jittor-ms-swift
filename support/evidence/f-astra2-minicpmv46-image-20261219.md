# MiniCPM-V 4.6 图像描述 · 修复版 CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · [SHA-256](f-astra2-minicpmv46-image-20261219.json)

`OpenBMB/MiniCPM-V-4.6` · `9e1c1e66` · COCO val2017 `000000039769.jpg`

| Step | CUDA | JUnit (s) |
|---|---|---|
| PyTorch 2.11.0+cu130 · `250607.0` | qh13 · 1 × RTX 4090 | 16.385 |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/47ed94595d607460bf0f3c5d0ec88ea5dec080a6) · `278688.0` | qh04 · 1 × RTX 4090 | 249.572 |

两个 Step 各通过 1 项，无失败、错误或跳过。复用原生端测试副本，已比对官方函数与推理辅助函数的语法树。候选端直接执行原测试文件。两端使用已核验的 8 个模型文件和原图，本地代理各提供两次相同图片。保留提示、关闭思考模式、128 个生成词元和两条模板路径的回答逐字相等断言。

四次调用的 231 个输入 ID 相同。每端内部的回答与生成 ID 均相同。跨端前 81 个生成词元相同，第 82 个为原生 1901、候选 280。仅计限定 L1，未达跨端 L2。

候选端使用 Transformers 5.7.0、BF16、cuBLAS 12.4.5.8、cuDNN 9.19.0.56、`CUDA_LAUNCH_BLOCKING=1` 和 `JT_PARA_OPT_LEVEL=4`。私有 Transformers 副本以子类关系检查模块。原图的 uint8 双三次缩放沿用独立 torchvision 预处理进程，该进程不可见 GPU。模型在单卡 Jittor 上执行，后端回退为零，Welford 源码缓存命中 111 次。

`278531.0` 在两条路径的第 88 个词元分叉。关闭融合的 `278587.0` 仍出现差异。使用独立缓存和块内归约后，单词元诊断 `278598.0` 的 109 个检查点均一致，随后完整原断言通过。此结果仅覆盖上述配置。
