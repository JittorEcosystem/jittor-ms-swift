# llava-v1.6-mistral-7b 独立配置验收

`tests/test_align/test_template/test_vision.py::test_llava` · [cdd3e5ea4](https://github.com/King-Wood-Shen/jittor/commit/cdd3e5ea42041be8defa3843de962fd6d3e65a54) · [JSON](f-astra3-llava-next-profile-20261218.json)

原生 276932.0 与 Jittor 277314.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.48.3。Jittor 采样显存峰值为 15,838 MiB，回退 0 次。

Jittor cdd3e5ea4 按当前模块加载权重，向调用方汇报带前缀的缺失键和多余键，公开严格加载检查保留。使用原生 CUDA SDPA，关闭可选 FlashAttention 扩展。两端均使用 LLaVA-NeXT bce12e479 和同一 CLIP 视觉塔。原生和 Jittor 分别报告 393 和 290 条警告，均包含向 meta 参数复制不生效的警告。问候和图片回复的日志文本一致。官方节点只执行推理，无文本断言或 Jinja 切换，此结果不能证明视觉塔各层权重均已正确载入。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 复核

完成带图追问并描述小猫，无相等断言。跨端所记录回复相同。仅按上述配置计入原例验收一次，保留原始记录。未计模型 L2、训练或性能。[双端回执和回复摘要](vision-pairs-20261231.json)
