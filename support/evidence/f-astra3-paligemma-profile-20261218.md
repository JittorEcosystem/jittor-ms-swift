# paligemma-3b-mix-224 独立配置验收

`tests/test_align/test_template/test_vision.py::test_paligemma` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-paligemma-profile-20261218.json)

原生 276173.0 与 Jittor 276321.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.56.2。Jittor 采样显存峰值为 11,838 MiB，回退 0 次。

对 cat.png 的 detect cat 请求，两端均返回官方指定的完整字符串 `<loc0000><loc0000><loc1022><loc1022> cat`。276232.0 首次编译后视觉前向超时，276321.0 复用缓存后用例耗时 84.86 秒。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

猫类别与四个位置标记全文一致。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
