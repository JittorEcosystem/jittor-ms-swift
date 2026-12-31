# SenseNova-SI-1.1-InternVL3-8B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_sensenova_si` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-sensenova-si-profile-20261218.json)

原生 276959.0 与 Jittor 277333.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.51.3。Jittor 采样显存峰值为 15,960 MiB，回退 0 次。

离线加载时将模型引用映射到已核验的快照，为含小数点的版本目录补齐动态模块包路径。两端模型 Python 文件哈希一致。277233.0 校验 64 和 128 维 BF16 FlashAttention CUDA 内核。默认模板和带官方指定系统提示的 Jinja 模板各完成问候及图片问答，原始回复相等断言通过。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

两模板的 7 字符回复一致。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
