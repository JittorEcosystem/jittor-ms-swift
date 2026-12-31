# Qwen2.5-VL-3B-Instruct · CUDA L1 · 312953.0

[tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py#L130)

2026-12-28，cscg-qh08 单张 RTX 4090，Slurm 退出 0:0。JUnit 用时 711.037 秒，1 项通过，无失败、错误或跳过。原始视频全文断言通过。与原生 307014.0 比对，26 个提示 token、64 个输出 token 和完整文本均一致。工作进程的 3,754,622,976 个参数都是 cuda:0 上的 Jittor Var，父进程和工作进程回退均为 0。

[视频独立配置](https://github.com/JittorEcosystem/jittor-ms-swift/commit/53e3563efb7e3ca5e51c14f951eb2fb0f026916b)使用 vLLM 0.29.0，限制为单序列，跳过多模态预分析，每批最多 3072 个 token。保留原模型、18 帧输入、8192 上下文、0.6 显存比例与原断言。该配置校正视频采样率元数据与视觉计算顺序，预填充 110 处摘要已在 312450.0 核对。312554.0 的第 4 个输出 token 曾偏离原生。关闭自动图重放后，按实际块表读取原缓存，使用单 token 投影与 22 分块注意力。312840.0 的前三次解码在语言第 0 层共 45 处摘要与原生一致。

本项仅登记该配置的 CUDA L1 功能结果。完整性能与跨环境数值验收仍待验证。

Qwen/Qwen2.5-VL-3B-Instruct

SHA-256

- test_vllm_vlm.py d4ec570b932924562b780308b126e366fad5340c9887d9cdfb49f0b85f72913f
- baby.mp4 fc6562a172eb9cb3c760a3c9992349c1faa2c793c112b7b9e50bd5cb17c2164d
- model-00001-of-00002.safetensors 41a8895c164b4d32bae6b302f4603fcbc1797f32dafa45c7e9bcda23c6755df8
- model-00002-of-00002.safetensors 365531ff8752420e89dee707b79d021fb2d6e25abafe486f080555a4fe6972e4
- raw.log e4b83038ba212ac8bcc1c9944edccc1929f5dc73daa6062b1404e1ac44148a32
- runner.log 922579d454f484c4ed3adf2a4cb3a057ab7027ecad58e6cd36bed2c1f2d50e31
- junit.xml a656ad845f327471456173caf1bc2ea08b339c2cf2af0267296ce59a91fbf6c6
- generation-trace.jsonl e4739eb4c9040bff40b3981c345a4e1a5f29321bc7bd5af92c31fef35ef6c7f9
- worker-evidence.json f1222f9aa61966a972293a7f87f9aaa17badaf46032900b7008a6544440877a6
- receipt.json b840a9ef3a19892d89b78322555978c67bb6d58d4781b4e46d946e78a1455e6a
- step 0dafc10061e998ed14993c255f8a356fcf8a263ab4d7630140ed8f2c212c5527
- device 9f1d0f5327417c9a6b9348746fcc311361c9a0c8940bf626e02fd6688a1c57d6

## CUDA v2 视频原例

固定源码只断言视频描述全文。原生 307014.0 在 qh04 运行 vLLM 0.7.3，候选 312953.0 在 qh08 运行上述 0.29.0 配置，各用一张 RTX 4090。两端通过原断言，按限定配置验收一次，沿用已有 L1 记录。保留上述历史失败。

[加载与对照记录](qwen25-video-324056.json)中的 324037.0 与 324056.0 各用 qh06 一张 RTX 4090，只加载不生成。824 个源张量对应两端 644 和 580 个 BF16 参数，数值与源文件一致，输入输出嵌入共享。32 块视觉 MLP 的权重与偏置融合解释了 64 项计数差异。调度上限分别为 256 和 1 个序列、8192 和 3072 个批词元，实际均为单请求。

原生视觉缓冲区存频率，候选保存旋转缓存及输入归一化参数。语言旋转缓存前 8192 行共 1048576 项，103 项不同，首差在零起算第 459 行，最大绝对差 0.00390625。此配置预填充和解码通过 [旋转算子](https://github.com/JittorEcosystem/jittor-ms-swift/blob/53e3563efb7e3ca5e51c14f951eb2fb0f026916b/tools/astra3_q25/video_decoder/rotate.cu) 直接按位置计算。独立预填充记录中首步 151936 个分数均有限且一致，后 63 步没有完整分数记录。未计 L2。原例无训练、恢复或性能目标，不计 L3、L4。
