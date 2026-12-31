# Phi-3.5-vision-instruct 独立配置验收

`tests/test_align/test_template/test_vision.py::test_phi3_vision` · [507974bb1](https://github.com/King-Wood-Shen/jittor/commit/507974bb1b2920ff6788e7221dee438182b9d220) · [JSON](f-astra3-phi35-vision-profile-20261218.json)

原生 276141.0 与 Jittor 276841.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 9,538 MiB，回退 0 次。

官方用例分别用默认和 Jinja 模板完成文本问答与带图追问，共四次生成。该用例没有回复相等断言。模型处理器直接向 torchvision 传入 PIL 图像，原路径在缩放时访问 shape，在填充时访问 ndim。276587.0 复现填充失败，修复后使用 Pillow 完成缩放和常量填充，276688.0 通过独立 CUDA 回归。最终运行复用了 64 维和 96 维 FlashAttention 内核，先前失败和编译超时记录均保留。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板均完成幼猫问答，无相等断言。跨端所记录回复不同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
