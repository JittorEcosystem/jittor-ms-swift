# Qwen2-Audio

`tests/test_align/test_vllm_vlm.py::test_qwen2_audio`

315541.0 (cscg-qh04, 14730 MiB) · 315681.0 (cscg-qh04, 15580 MiB)

使用原始 weather.wav 和官方请求。Swift 通过 librosa 将音频重采样到 16 kHz。双端预检得到相同的 32,800 个采样点、51 个音频词元和 82 个展开后词元。两端均为 BF16、eager、8192 上限和 0.6 显存比例。原生暂存上限为 9 GiB，仅覆盖 MLP。候选为 13 GiB，另含注意力投影，使用 Triton 注意力。关闭 UVA 直访。默认重采样路径此前两端均未通过断言。

原生和候选各用一张 RTX 4090，均通过官方原断言。上方显存为各步采样峰值。候选父进程退出时回退计数为零，工作进程仅核验启动状态。未采集逐词元分数，不计入 L2 或固定版验收。

[JSON](cuda-unit-315681.json) · [8f3a06f](https://github.com/JittorEcosystem/jittor-ms-swift/commit/8f3a06f108d8a385b4e4e76397a5a9da1dbc55f7)
