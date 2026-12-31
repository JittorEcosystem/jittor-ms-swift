# GPT-OSS-20B MXFP4 · test_llm.py · CUDA L1

## CUDA v2 · 限定配置模板验收

原生 313435.0 和候选 313733.0 均在最终消息中满足官方身份回复断言。核对原始 JUnit、请求、460 项状态及全部 128 个生成词元，双端回复一致，候选回退为零。生成达到原上限，未检查更长回复。

两端逐步检查分数有限性。额外数值比较仍失败。仅核验测试要求的模板身份回复，不据此评价通用 MXFP4 量化质量、困惑度或其他输入。 本项没有训练、恢复或性能要求。仅计原例功能，不新增数值 L2。

## 历史记录

`tests/test_align/test_template/test_llm.py::test_gpt_oss` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py) · [d4e154f](https://github.com/JittorEcosystem/jittor-ms-swift/tree/d4e154fb087b34f22e92ef9b47eb4f32f9fd6fd2/tools/unit_cuda_mac2/mxfp4) · [JSON](a-gpt-oss-profile-313733.json)
原生 313435.0 用时 65 秒，Jittor 313733.0 用时 690 秒。两端在 qh04 各用单张 RTX 4090，设备不同。JUnit 各通过一项，候选零回退。

独立候选配置等到 MXFP4 数据与缩放均就绪再调用原打包器。按 FP32 逐步计算 YaRN 初始频率，从 CUDA 驱动查询共享内存上限，按 Triton 原规则处理空架构选项。

460 项状态和全部 128 个生成词元相同。128 步同前缀比较中，25739264 个分数有 9916611 个超过绝对和相对容差 0.01，首步已有差异，最大绝对差 4.859375。仅记录修复配置功能通过，L2 未通过。
