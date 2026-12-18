# InternLM3 修复配置验收

`tests/test_align/test_template/test_llm.py::test_internlm3` · `Shanghai_AI_Laboratory/internlm3-8b-instruct` · [适配代码 28309255](https://github.com/JittorEcosystem/jittor-ms-swift/commit/283092559239e053398d51c3ed0dc051b541c102)

Jittor 在 cscg-qh04 单张 RTX 4090 上通过 Step 274404.0，采样峰值 19568 MiB。校验 15 个模型文件，核实设备隔离和零回退。官方测试、断言和磁盘上的 Swift 源文件保持不变。先补齐远程代码所需的 LossKwargs 类型声明。274295.0 的默认和 Jinja 首轮输入分别为 11 和 108 个 token。分词器不启用默认系统消息，旧注册沿用了 InternLM2 的提示。本配置用 Swift 注册接口给 InternLM3 单独注册 ChatML，保留显式系统消息。两种模板第二轮回复完全相等。

原生 PyTorch 253709.0 仅作历史对照。此项单列修复配置的功能结果，固定版通过数、独立数值及性能计数保持不变。见[设备及文件证据](e-astra2-internlm3-profile-20261217.json)。
