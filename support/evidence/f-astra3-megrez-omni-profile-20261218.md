# Megrez-3B-Omni 独立配置验收

`tests/test_align/test_template/test_vision.py::test_megrez_omni` · [7c7ee2fad](https://github.com/King-Wood-Shen/jittor/commit/7c7ee2fadcde2d8fe87f4d3bc012512fa649c525) · [JSON](f-astra3-megrez-omni-profile-20261218.json) · [Swift f9ec2b8b9](https://github.com/King-Wood-Shen/ms-swift/commit/f9ec2b8b9452a0f14a8a37a45b2cf9941c83b45a)

原生 276893.0 与 Jittor 277131.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 9,750 MiB，回退 0 次。

原版加载器在 276689.0 未返回模型与处理器对。两端使用独立 Swift 提交 f9ec2b8b9，调用父类的成对加载接口。Jittor 提交 7c7ee2fad 补齐函数命名空间导出，并让三维图像通过批量 unfold 路径。官方用例先进行两轮问答，再用图片和 weather.wav 联合推理，天气描述全文断言通过。该用例未切换 Jinja。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
