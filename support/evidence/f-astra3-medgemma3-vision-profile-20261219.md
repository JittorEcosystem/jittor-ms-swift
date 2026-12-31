# medgemma-4b-it 独立配置验收

`tests/test_align/test_template/test_vision.py::test_medgemma3_vision` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-medgemma3-vision-profile-20261219.json)

原生 276373.0 与 Jittor 277723.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 11,922 MiB，回退 0 次。

默认模板与 Jinja 的回复通过原始相等断言。此前多次运行的第 49 个词元出现 12461 与 7217 的分歧，关闭低精度归约或单独切换注意力路径仍有差异。逐层读取视觉输出后，两次前向 32 处记录相同。最终独立配置使用 `lazy_execution=0`，关闭可选 FlashAttention 扩展，无逐层诊断钩子。此次两端各两轮的 128 个生成词元逐项相同。该结果仅覆盖上述配置的一次完整运行，默认配置的稳定性仍待验证。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板的 557 字符回复一致。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
