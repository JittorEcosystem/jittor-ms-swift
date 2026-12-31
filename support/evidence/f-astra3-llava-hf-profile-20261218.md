# llava-v1.6-mistral-7b-hf 独立配置验收

`tests/test_align/test_template/test_vision.py::test_llava_hf` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-llava-hf-profile-20261218.json)

原生 276791.0 与 Jittor 277165.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 15,722 MiB，回退 0 次。

官方用例在默认模板和 Jinja 模板下各执行一次问候和一次带图问答，并断言两次会话的回复完全相同。两端分别通过此断言。冷编译超时后，277116.0 完成 128 和 64 维 FP16 FlashAttention 内核的 CUDA 校验。复测沿用原模型精度、输入和断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板的 26 字符回复一致。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
