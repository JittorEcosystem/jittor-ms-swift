# Ovis2-2B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_ovis2` · [181850d81](https://github.com/King-Wood-Shen/jittor/commit/181850d81026c7dce3f2293cce24573d875deded) · [JSON](f-astra3-ovis2-ordered-rms-profile-20261219.json)

原生 278141.0 与 Jittor 278701.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.2。Jittor 采样显存峰值为 5,806 MiB，回退 0 次。

该配置使用 CUDA 13 和视觉数学 SDPA。仅在 `JITTOR_OVIS2_ORDERED_RMS=1` 时为 AIMv2 的 1024 通道 BF16 CUDA 推理启用有序归约。模型文件、权重及原始断言均保留。278503.0 核实 5,120 个均值。278590.0 的 34 个检查点中 33 个逐值相同，包括全部 24 个视觉块。278604.0 的词元头投影相同，归一化有 2,259 项差异，最终词元有 2,099 项差异，最大绝对差约 1.91 × 10⁻⁵。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

原生 qh04 与候选 qh06 各一张 RTX 4090。运行前后 532 个 Swift 文件和原测试脚本均匹配 ff512877。[候选加载回执摘要](ovis2-received-278701.json)与原生的 14 文件清单、版本和模型相符。两端使用同一张 cat.png 和数学 SDPA，均通过原断言的 200 字符前缀检查。仅验收此配置一次。上文视觉头差异保留，[独立算子对照](ovis2-head-319031.json)不计入官方验收。无模型 L2、训练或性能计入。
