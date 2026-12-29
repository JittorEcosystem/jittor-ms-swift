# Step-Audio-2-mini · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_step_audio2_mini`

MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · `stepfun-ai/Step-Audio-2-mini` · `3deee647`

两端均通过官方原例，测试函数和辅助函数保持不变，设备选择限定为分配到的 GPU。每次使用 1 张 RTX 4090、Transformers 4.53.3、原有的 128 词元上限和同一份离线音频。两份 JUnit 各通过 1 项，无跳过。两份运行日志中均核到原断言要求的完整回答。L2 仅覆盖返回文本，未验证训练、性能或 logits 一致性。

Jittor 使用候选配置。CPU 预处理由独立进程执行 TorchAudio 2.11 重采样和 Torch 2.11 对数梅尔频谱计算。模型运行在 Jittor CUDA 上，报告的后端回退次数为 0。关闭 cuDNN 自动调优，采用 BF16 层归一化，对转置投影输入做连续化，将整数标量张量按基本整数索引处理。CUDA 小张量验证表明，修正索引后嵌套切片赋值才写回父张量。结论不覆盖默认安装或纯 Jittor 音频预处理。

| 后端 | Step | 节点 | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 249415.0 | cscg-qh13 | 9.547 | `8d2ea438485600dd122fc14a0c15dfb03d9d26fbbda3ab896b98f7bc0d055566` |
| Jittor | 315202.0 | cscg-qh06 | 575.164 | `8f9135eccd2af4f473ea2c79685075b1843c7d0caff3fbbfbea94c2a4df2b4fe` |

SHA-256

- test_audio.py · `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`
- WAV · `cb86b70e0c77767a97c7a6faebf520cd0ac73b948540a497560d5b2fbef3744c`
- 两端回答 (UTF-8) · `445a74cfaf7c222b4e3d9793a3bfa825ec5f44176fe2538d8f2cef831cd5c195`
- Jittor runtime · `0ef293674c668cb5ff2f43b5f5b690be4381fc4a76674e99f851cce309b0d6c0`
