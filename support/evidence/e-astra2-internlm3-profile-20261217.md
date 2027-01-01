# InternLM3 修复配置验收

`tests/test_align/test_template/test_llm.py::test_internlm3` · `Shanghai_AI_Laboratory/internlm3-8b-instruct` · [适配代码 28309255](https://github.com/JittorEcosystem/jittor-ms-swift/commit/283092559239e053398d51c3ed0dc051b541c102)

Jittor 在 cscg-qh04 单张 RTX 4090 上通过 Step 274404.0，采样峰值 19568 MiB。校验 15 个模型文件，核实设备隔离和零回退。官方测试、断言和磁盘上的 Swift 源文件保持不变。先补齐远程代码所需的 LossKwargs 类型声明。274295.0 的默认和 Jinja 首轮输入分别为 11 和 108 个 token。分词器不启用默认系统消息，旧注册沿用了 InternLM2 的提示。本配置用 Swift 注册接口给 InternLM3 单独注册 ChatML，保留显式系统消息。两种模板第二轮回复完全相等。

[原始回执](e-astra2-internlm3-profile-20261217.json)中的 PyTorch 253709.0 与 Jittor 274404.0 各自通过原例的 Swift 与 Jinja 第二轮回复相等断言。原生测试文件把导入和日志初始化移到了模块顶层，测试和辅助函数的语法树一致。两端均采用不自动添加系统消息的 ChatML 模板。仅登记这一修复配置，保留原配置失败。

[补采记录](internlm3-replies-326918.json)来自 326918.0，qh04 单张 RTX 4090。两个独立进程各用同一份 15 文件检查点、Transformers 4.56.2 和 BF16。每端两种模板各执行两轮对话。首轮均回应问候，第二轮面对仅含图片占位符的文字，均说明无法直接看图并请求描述。各端模板间第二轮相等，跨端措辞不同。候选零回退。原例只比较模板回复，不涉及浮点数值、训练恢复或性能，L2、L3、L4 均不计。
