# MiniCPM-V 2.6

`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_6`

候选 314748.0 在 cscg-qh04 使用一张 RTX 4090，原断言通过，显存采样峰值 14836 MiB。父进程回退计数为零，工作进程仅核验启动状态。原生 314338.0 的原始文本断言失败。仅登记候选修复配置，不计双端、L2 或固定版验收。

两端采用 BF16、4096 上限、0.6 显存比例和 7 GiB 语言层暂存预算。原图的五个切片哈希一致。候选为旧版视觉模块提供首维索引操作，并在三维 unfold 调用时补入再移除批次维。重复和空索引均验证通过。原生生成的描述后半段措辞不同。

[JSON](cuda-unit-314748.json) · [6ee8a1b](https://github.com/JittorEcosystem/jittor-ms-swift/commit/6ee8a1b80b10219bfc55688a1be827f7db1770d1)

原生 316492.0 在 qh06 用一张 RTX 4090，匹配候选的 V1、语言层 Triton Attention、视觉层 FlashAttention 和同步调度。128 秒后原始文本断言仍失败。首次不同在第 137 个字符，重编码第 31 个词元预期为 `gaze`，实际为 `fur`。保留候选 314748.0，未重复测试。
