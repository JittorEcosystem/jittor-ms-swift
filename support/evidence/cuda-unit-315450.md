# Qwen2.5-Omni

`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`

314248.0 (cscg-qh04, 15332 MiB) · 315450.0 (cscg-qh04, 16671 MiB)

原例仅要求视频回答非空，未运行注释中的音频请求。两端使用相同的 baby.mp4、BF16、8192 上限、0.6 显存比例、eager 和 9 GiB CPU 权重暂存配置。候选使用 Triton Attention、同步调度、音频塔无可选 FA2 的分支、零维标量消息兼容及 MRoPE 位置写回修复。离线预检中，两端 Decord 均取 18 帧，缩放到 364×644，转 uint8 后 25.5165% 的通道值有差异，最大绝对差 11。原生结束时出现资源跟踪警告。候选可选库加载和主机缓存清理有警告。未验证回答相同。

原生和候选各用一张 RTX 4090，均通过官方原断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

[JSON](cuda-unit-315450.json) · [21c6b9e](https://github.com/JittorEcosystem/jittor-ms-swift/commit/21c6b9edbd5d47c42417fc0a6d384e651a513220)
