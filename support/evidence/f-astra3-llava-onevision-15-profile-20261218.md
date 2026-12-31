# LLaVA-OneVision-1.5-4B-Instruct 独立配置验收

`tests/test_align/test_template/test_vision.py::test_llava_onevision1_5` · [d389a4cef](https://github.com/King-Wood-Shen/jittor/commit/d389a4cef7573c123f54c3fed094b8c79652ab9c) · [JSON](f-astra3-llava-onevision-15-profile-20261218.json)

原生 276302.0 与 Jittor 276722.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 15,540 MiB，回退 0 次。

官方用例使用 demo.jpeg，要求默认模板和 Jinja 模板生成的完整回复相同。视觉编码器将形状为 [1, D] 的分类标记写入形状为 [D] 的一行时失败，276436.0 独立复现。修复赋值时对前导单例维度的处理后，276446.0 的 CUDA 回归通过。保留此前失败和编译超时记录，276722.0 复用扩展缓存完成两轮生成并通过原断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板的 605 字符回复一致。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
