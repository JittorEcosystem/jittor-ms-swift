# Mini-InternVL 4B Phi-3 图片单测 · CUDA v2

`tests/test_align/test_template/test_vision.py::test_internvl2_phi3` 在限定配置下通过 L1 和 L2。固定版 [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) 使用 OpenGVLab/Mini-InternVL-Chat-4B-V1-5。原函数分别调用默认与 Jinja 模板，没有固定文本断言。[复核摘要](phi3-eager-v2-279445.json)

两端使用 Transformers 4.46.3、BF16 和 eager 注意力。Jittor [8f5eb88d](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) 在独立进程中禁用 FlashAttention 导入，语言层使用 Phi3Attention，视觉层关闭 FlashAttention。归档脚本将 Swift 根目录设为独立副本，复核该副本的 532 个 Swift 文件和测试文件均与固定版相同。

[原生 pytest](b-mini4b-phi3-original-l1-20261210.md) 253541.0、[数值对照](f-astra3-mini-internvl4b-phi3-profile-20261220.md) 269091.0 的原生阶段、Jittor 279445.0 和无分数采集的 279549.0 各使用一张 RTX 4090。四次请求的输入和生成 ID 分别与原生一致。两套模板均回答问候并辨认出小猫，最后一条回复达到 128 词元上限。269091.0 的旧候选采集改变了生成结果，整个作业仍为失败。原 FlashAttention 配置的图片分歧也保留。

候选回退为零。541 个参数共 4,146,855,936 个值与原生一致。[加载复核](phi3-buffers-315743.json) 315743.0 和 315743.1 确认首次前向前均无具名缓冲区，32 层旋转频率均延迟初始化。复核 274 步全部 8,773,480 个 FP32 分数，均有限且逐项相同。仅计本配置一次。该例无训练或恢复步骤，无性能要求或性能声明，L3 和 L4 不适用。
