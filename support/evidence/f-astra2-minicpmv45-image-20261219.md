# MiniCPM-V 4.5 图像描述 · 修复版 CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

`OpenBMB/MiniCPM-V-4_5` · `fdf79bdaada6f9ec177912b633d7a9d868305af2` · [SHA-256](f-astra2-minicpmv45-image-20261219.json)

| Step | CUDA | Transformers | JUnit (s) |
|---|---|---|---|
| PyTorch 2.13.0+cu130 · `276193.0` | qh04 · 1 × RTX 4090 | 4.56.2 | 21.802 |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/6e97e638f7ae78bebc7da1ccbe6a09af45f85abd) · `278250.0` | qh04 · 1 × RTX 4090 | 4.51.3 | 93.313 |

两端各通过 1 项，失败、错误、跳过均为零。每个 Step 校验了同一版本的 24 个模型文件。原图为 COCO val2017 的 000000039769.jpg，每端读取两次并核验摘要。保留原提示、生成配置及两条路径回答逐字相等的断言。四次输入的 220 个 ID 相同。每端内部两次回答一致，跨端措辞不同，仅计 L1。

候选端启用 `CUDA_LAUNCH_BLOCKING=1`，使用 BF16，关闭自动和异步 flush。即使原脚本设置四个可见设备，Slurm 隔离后也只见一张卡。显存采样最高 19,150 MiB，后端回退为零。FlashAttention 计数为 9,216，两个扩展在执行前后摘要一致。Welford 内核源码缓存命中 169 次。

原始 `276794.0` 两路回答不同。`278160.0` 在初始化无存储权重时失败，修复版跳过对 meta 参数的实际写入，并支持可选注意力掩码类型查询。私有 Transformers 副本用子类关系识别模块。保留 `278194.0` 超时和 `278248` 扩展重新链接后旧哈希检查失败的记录。后者未启动计算 Step。本记录不覆盖默认安装、异步执行、跨端数值对齐或视频用例。
