# Megrez-3B-Omni 独立配置验收

## CUDA v2 固定原例验收

[回执复核](megrez-omni-277131.json)确认两端的 29 份模型文件清单、两次图片输入和 weather.wav 摘要一致。两端均回应问候并识别小猫，图片描述的措辞不同。图文音频请求的 99 字天气回复逐字满足上游原始断言。两份 JUnit 各通过一项，候选零回退。验收限于下述加载器修复配置。

单独采分的原生 311710.0 与候选 311899.0 在第 4 步出现数值差异，候选在第二轮超时。该诊断没有通过数值验收。原例返回文本，不要求逐步分数、训练恢复或性能测试。此次仅增加模板功能和完整原例计数。

## 历史记录

`tests/test_align/test_template/test_vision.py::test_megrez_omni` · [7c7ee2fad](https://github.com/King-Wood-Shen/jittor/commit/7c7ee2fadcde2d8fe87f4d3bc012512fa649c525) · [JSON](f-astra3-megrez-omni-profile-20261218.json) · [Swift f9ec2b8b9](https://github.com/King-Wood-Shen/ms-swift/commit/f9ec2b8b9452a0f14a8a37a45b2cf9941c83b45a)

原生 276893.0 与 Jittor 277131.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 9,750 MiB，回退 0 次。

原版加载器在 276689.0 未返回模型与处理器对。两端使用独立 Swift 提交 f9ec2b8b9，调用父类的成对加载接口。Jittor 提交 7c7ee2fad 补齐函数命名空间导出，并让三维图像通过批量 unfold 路径。官方用例先进行两轮问答，再用图片和 weather.wav 联合推理，天气描述全文断言通过。该用例未切换 Jinja。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
