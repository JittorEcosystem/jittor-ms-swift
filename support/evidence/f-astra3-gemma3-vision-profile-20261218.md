# gemma-3-4b-it 独立配置验收

`tests/test_align/test_template/test_vision.py::test_gemma3_vision` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-gemma3-vision-profile-20261218.json)

原生 276152.0 与 Jittor 276281.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 12,458 MiB，回退 0 次。

默认模板和 Jinja 回复的前 80 个字符均与官方预期一致。276199.0 首次编译后在视觉前向超时，276281.0 复用编译缓存后通过，未修改输入或断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板前 80 字符与原文一致。跨端所记录回复不同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
