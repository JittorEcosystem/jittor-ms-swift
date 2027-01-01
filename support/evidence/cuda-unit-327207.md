# CUDA L1 · 327207.0

[tests/test_align/test_template/test_vision.py::test_ovis1_6](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L420)

[原生 318115.0](ovis16-gemma-318115.json) 和 [Jittor 327207.0](ovis16-gemma-327207.json) 分别在 qh10 和 qh04 实配一张 RTX 4090，各通过一项官方 pytest。两端使用 Transformers 4.51.3、AIDC-AI/Ovis1.6-Gemma2-9B、相同五片权重和原图。Jittor 2.0.2 在 cuda:0 上加载 10,206,910,518 个 BF16 参数，调用前后均为零回退。

本次使用运行时兼容处理远程模型的 GenerationMixin 分派、稠密布局和 split 参数。输出头与嵌入共享权重，遇到 FP32 输入时按词表每 12,800 行分块投影，依次拼回全部 256,000 行，共执行 116 次。验收限于该配置。

原断言要求 Swift 和 Jinja 回答一致。每端两轮的模板间回答和生成 ID 均相同。跨端四次输入 ID 全部一致，首轮 14 个生成词元相同。带图回答均描述灰白小猫、大眼和竖耳，原生 49 个词元，候选 44 个。仅计模板功能 L1，未验证数值或性能。
