# Intern-S1-mini 独立配置验收

`tests/test_align/test_template/test_vision.py::test_interns1` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-intern-s1-mini-profile-20261218.json)

原生 276181.0 与 Jittor 276401.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.55.4。Jittor 采样显存峰值为 17,804 MiB，回退 0 次。

两端均执行默认模板、Jinja 和 Hugging Face 推理。官方用例在断言前用 Hugging Face 回复覆盖 Jinja 结果，实际断言是默认模板回复等于 `<think>` 加上 Hugging Face 回复。276035.0 遇到图像地址处理错误，276085.0 传输超时。276257.0 和 276327.0 在首次运行和 FlashAttention 编译期间超时，276401.0 复用缓存完成编译并通过，用例耗时 568.22 秒。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

运行两模板，原断言比较默认回复和加上 `<think>` 前缀的 HF 回复。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
