# InternLM-Chat-7B 修复配置验收

`tests/test_align/test_template/test_llm.py::test_internlm` · `Shanghai_AI_Laboratory/internlm-chat-7b` · [适配代码 e5d4ef5a](https://github.com/JittorEcosystem/jittor-ms-swift/commit/e5d4ef5aa99e06dee1eafed35928458f1bc0d7fd)

Jittor 在 cscg-qh13 单张 RTX 4090 上通过 Step 274437.0，采样峰值 16558 MiB。校验 20 个模型文件，核实设备隔离和零回退。官方测试、断言和磁盘上的 Swift 源文件保持不变。依次解决传输归档多余文件、旧模型缺少生成接口及旋转位置编码的形状类型问题。按哈希匹配模型后接入 Transformers 的 GenerationMixin 和传统缓存，在内存中把四处 expand 调用改为逐维传参。原例只执行默认模板两轮推理。

原生 PyTorch 253519.0 仅作历史对照。此项单列修复配置的功能结果，固定版通过数、独立数值及性能计数保持不变。见[设备及文件证据](e-astra2-internlm-chat7b-profile-20261217.json)。
