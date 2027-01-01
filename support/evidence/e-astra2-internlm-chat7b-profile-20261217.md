# InternLM-Chat-7B 修复配置验收

`tests/test_align/test_template/test_llm.py::test_internlm` · `Shanghai_AI_Laboratory/internlm-chat-7b` · [适配代码 e5d4ef5a](https://github.com/JittorEcosystem/jittor-ms-swift/commit/e5d4ef5aa99e06dee1eafed35928458f1bc0d7fd)

Jittor 在 cscg-qh13 单张 RTX 4090 上通过 Step 274437.0，采样峰值 16558 MiB。校验 20 个模型文件，核实设备隔离和零回退。官方测试、断言和磁盘上的 Swift 源文件保持不变。依次解决传输归档多余文件、旧模型缺少生成接口及旋转位置编码的形状类型问题。按哈希匹配模型后接入 Transformers 的 GenerationMixin 和传统缓存，在内存中把四处 expand 调用改为逐维传参。原例只执行默认模板两轮推理。

[历史测试回执](e-astra2-internlm-chat7b-profile-20261217.json)记录了原生 PyTorch 253519.0 和 Jittor 274437.0。原生文件将导入和日志初始化移至模块顶层，目标函数与推理助手的语法树与固定版相同。候选文件与固定版摘要一致。原例只要求默认模板完成两轮对话，没有跨端数值阈值。

[补采记录](internlm-replies-327087.json)来自 327087.0，qh07 单张 RTX 4090，耗时 465 秒，含传输及双端运行。此前 326916.0 在原生端访问空动态缓存失败。本次仅在哈希匹配的模型上为原生端选择传统缓存，与候选配置一致。独立进程分别加载同一份 20 文件检查点，使用 Transformers 4.56.2、FP16、温度 0 和 128 词元上限。两端均先回应问候，再对没有图片内容的占位符请求更多上下文。消息历史和回复一致，候选零回退。

仅验收上述修复配置的模板功能。无独立数值、训练恢复或性能要求，不增加 L2、L3、L4 计数，不外推到未修改的默认配置。
