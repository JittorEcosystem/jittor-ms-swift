# SAIL-VL2-2B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_sailvl2` · [3a033d006](https://github.com/King-Wood-Shen/jittor/commit/3a033d006705f1bfb5c86ee92ca2910a63591057) · [JSON](f-astra3-sailvl2-cudnn19-profile-20261219.json)

原生 278138.0 与 Jittor 278472.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.53.3。Jittor 采样显存峰值为 6,660 MiB，回退 0 次。

沿用官方 SAIL-VL2-2B 图像、提示及文本断言。两端使用 BF16 和数学 SDPA。Jittor 使用双端缩放、FP32 矩阵乘归约及隔离的 cuDNN 9.19.0.56，运行时已核对 8 个 cuDNN 库的加载路径。保留此前第 47 或第 60 个生成词元开始偏离的记录。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

回复包含原例指定段落。跨端所记录回复不同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
