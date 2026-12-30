# Kimi-VL-A3B-Instruct

`tests/test_align/test_vllm_vlm.py::test_kimi_vl`

315247.0 (cscg-qh10, 15008 MiB) · 319377.0 (cscg-qh06, 15524 MiB)

两端使用 BF16，显存比例 0.6，上限 4096 词元，专家权重暂存设置 23 GiB。候选使用 vLLM 0.29 的 VLLM_MLA_DISABLE=1 和 TRITON_ATTN，按 LBHNC 布局展开键值。RGB 图片使用 PIL 黑边补齐。两端输入各 808 个词元，分别生成 64 个。未验证压缩 MLA 写入。两端回答文本不同。

原生和候选各用一张 RTX 4090，均完成官方用例，原例只打印回答，没有文本断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

候选 Step 用时 466 秒，pytest 用时 436.70 秒。模型加载 56.20 秒，其中读取权重 25.74 秒。引擎初始化 158.90 秒，包含显存分析、KV 分配与预热。可选 DeepGEMM 探测因缺少 libtorch.so 发出警告，实际 MoE 使用 TritonExperts。

[JSON](cuda-unit-319377.json) · [2c93650](https://github.com/JittorEcosystem/jittor-ms-swift/commit/2c93650850640274be6bd3fb9eadc6e35307d790)
