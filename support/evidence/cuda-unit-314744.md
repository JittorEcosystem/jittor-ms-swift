# Keye-VL-8B-Preview

`tests/test_align/test_vllm_vlm.py::test_keye_vl`

候选 314744.0 在 cscg-qh04 使用一张 RTX 4090，原断言通过，显存采样峰值 15696 MiB。父进程回退计数为零，工作进程仅核验启动状态。原生 314626.0 的原始文本断言失败。仅登记候选修复配置，不计双端、L2 或固定版验收。

两端使用相同的 2916 个图像块、BF16、4096 上限、0.6 显存比例和 9 GiB 语言层暂存预算。候选保留官方 NumPy 位置计算，再将 int64 结果写回三行位置缓冲区。5 组边界对照逐值相同。候选满足前 200 字符断言，原生在该前缀内的措辞不同。

[JSON](cuda-unit-314744.json) · [50d253c](https://github.com/JittorEcosystem/jittor-ms-swift/commit/50d253c4c2e873a808b3a0e2d453b982144d1730)
