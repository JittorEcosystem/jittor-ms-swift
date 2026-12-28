# MiniCPM-V 2.5

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`

314545.0 (cscg-qh06, 14304 MiB) · 314602.0 (cscg-qh04, 14986 MiB)

直接读取原始 tokenizer.json，恢复 BPE 合并和换行。图像展开前的 19 个提示词元逐一匹配，原始图片的 5 个切片一致。两端使用 FP16，仅语言层 MLP 暂存 7 GiB，保留 4096 上限和 0.6 显存比例。候选采用 Triton 解码注意力。

原生和候选各用一张 RTX 4090，均通过官方原断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

[JSON](cuda-unit-314602.json) · [2d8cde5](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2d8cde537a5b0e05148ee4cc5402e8a5237f5b65)
