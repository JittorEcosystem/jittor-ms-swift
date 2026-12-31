# MiniCPM-V-4 独立配置验收

`tests/test_align/test_template/test_vision.py::test_minicpmv` · [1a4528f8c](https://github.com/King-Wood-Shen/jittor/commit/1a4528f8c861879cacf85d27005316df5f27727c) · [JSON](f-astra3-minicpm-v-4-profile-20261218.json)

原生 276115.0 与 Jittor 276631.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.55.4。Jittor 采样显存峰值为 9,496 MiB，回退 0 次。

原始单图用例要求回复前 100 个字符完全一致。初次加载时，模型的重采样模块无法从 torch.nn.functional 导入 DType 和 math。补齐导出后，图像预处理在三维 CHW 输入上调用 unfold 失败。修复为单图临时增加批维，计算后移除批维。276355.0 验证导入，276435.0 逐元素验证展开结果。保留先前失败和编译超时日志的哈希，最终复用已编译的 FlashAttention 扩展通过原断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

前 100 字符与原文一致。跨端所记录回复不同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
