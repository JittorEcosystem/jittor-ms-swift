# Qwen2.5-VL-7B-Instruct 独立配置验收

`tests/test_align/test_template/test_vision.py::test_qwen2_5_vl_batch_infer` · [ca001c0ae](https://github.com/King-Wood-Shen/jittor/commit/ca001c0aef5e4bf7e020fa98b12df49688cc23ab) · [JSON](f-astra3-qwen25-vl-batch-profile-20261219.json) · [Swift 2b5f53775](https://github.com/King-Wood-Shen/ms-swift/commit/2b5f5377583d48cd8580440977b1e872b612654d)

原生 277556.0 与 Jittor 277951.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.51.3。Jittor 采样显存峰值为 22,578 MiB，回退 0 次。

原版 276059.0 的视频回复不一致。诊断 277437.0 确认两条路径的每格时间为 1.08 秒和 1 秒。两端启用 QWEN25_VL_PROCESSOR_FPS=true，2b5f53775 在未指定采样参数时采用处理器默认帧率。原生保留只读位置编码跟踪。Jittor ca001c0ae 修复拼接与连续去重的设备选择、张量重复次数和原地按位或，关闭可选 FlashAttention。每个框架内，Swift 批量推理和直接调用模型的图像、视频回复均满足原始相等断言。跨框架视频生成的 90 个词元一致，图像生成从第 59 个词元起不同。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
