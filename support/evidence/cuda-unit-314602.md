# MiniCPM-V 2.5

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`

314545.0 (cscg-qh06, 14304 MiB) · 314602.0 (cscg-qh04, 14986 MiB)

直接读取原始 tokenizer.json，恢复 BPE 合并和换行。图像展开前的 19 个提示词元逐一匹配，原始图片的 5 个切片一致。两端使用 FP16，仅语言层 MLP 暂存 7 GiB，保留 4096 上限和 0.6 显存比例。候选采用 Triton 解码注意力。

原生和候选各用一张 RTX 4090，均通过官方原断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

[JSON](cuda-unit-314602.json) · [2d8cde5](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2d8cde537a5b0e05148ee4cc5402e8a5237f5b65)

## 独立分数对照

原生 316273.0 与候选 316274.0 分别使用一张 RTX 4090，耗时 146 秒和 129 秒，显存采样峰值为 14,304 和 14,986 MiB。两端沿用上方的 FP16 和暂存配置，仅调用原始推理函数，均退出 0。未重跑 pytest。候选每步回退计数均为零。

两端均逐字匹配官方断言中的 309 个字符。64 步的生成词元和最高分词元均一致。以原生分数为基准，按绝对和相对容差各 0.01 诊断，全部 64 步均有超差。8,208,384 个分数中有 6,919 个超差，最大绝对差 0.046875。未计入 L2 或固定版验收。

[逐步数据](vlm-score-316273.json) · [采集与核对代码](https://github.com/JittorEcosystem/jittor-ms-swift/commit/c9cc671c517007d184db43ce2ddbbbdd1daca417)
