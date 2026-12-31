# gemma-4-E2B-it 独立配置验收

`tests/test_align/test_template/test_vision.py::test_gemma4` · [005ea2da8](https://github.com/King-Wood-Shen/jittor/commit/005ea2da8faf479fc35b4fd2ef6f0c24eb620bc8) · [JSON](f-astra3-gemma4-vision-profile-20261218.json)

原生 276674.0 与 Jittor 277336.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 5.13.0。Jittor 采样显存峰值为 10,500 MiB，回退 0 次。

独立 Jittor 提交 005ea2da8 支持 RoPE 初始化时的 meta 张量标量运算、克隆和拼接，并提供调用方指定异常类型的 torch._check_with。277228.0 校验 64 与 256 维 BF16 FlashAttention CUDA 内核。官方用例只生成并打印一条图片描述，没有回复文本断言，也未切换 Jinja。两端各生成 128 个 token，第 33 个 token 首次不同，原生为 21549，Jittor 为 3538。仅计单次推理功能通过。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

打印幼猫描述，无相等断言。跨端所记录回复不同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
