# MiniCPM-o 2.6 双图比较 · 修复版 CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmo` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

`OpenBMB/MiniCPM-o-2_6` · `e6da914adef31de63b70309b86d851c222640efa` · [SHA-256](f-astra2-minicpmo-image-20261219.json)

| Step | CUDA | Transformers | JUnit (s) |
|---|---|---|---|
| PyTorch 2.13.0+cu130 · `276250.0` | qh09 · 1 × RTX 4090 | 4.51.3 | 19.286 |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/0d9593ee2188d021a620f670c1cb64e3bd131bc9) · `278470.0` | qh07 · 1 × RTX 4090 | 4.51.3 | 494.680 |

两个 Step 各通过一项，错误、失败、跳过均为零。两端分别核验同一版本的 41 个模型文件，按原顺序各读取两次 cat.png 和 animal.png。保留官方提示、生成配置和原文断言。四次调用的 722 个输入 ID、67 个生成 ID 和回答全文均相同。两端使用不同物理卡，未核验所有中间张量，仅计限定 L1。

候选端使用 BF16、cuBLAS 12.4.5.8 和 cuDNN 9.19.0.56，关闭自动和异步 flush。Slurm 隔离后仅见一张卡，采样显存峰值 18,658 MiB。后端回退为零，FlashAttention 命中 3,752 次，运行前后两个扩展的摘要均通过校验。

`278342.0` 在第 49 个生成词元分叉。固定原生视觉特征后，`278386.0` 的前 49 个词元一致。切换 cuDNN 后，`278420.0` 的四种布局均复现原生卷积哈希。`278439.0` 在冷编译期间超时，`278456.0` 完成预编译并验证注意力输出。此结果仅覆盖上述修复配置的双图用例。
