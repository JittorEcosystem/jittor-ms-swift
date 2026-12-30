# DocOwl2 独立配置验收

`tests/test_align/test_template/test_vision.py::test_doc_owl2` · [9796c1199](https://github.com/King-Wood-Shen/jittor/commit/9796c1199d4af4b35b43f869e48180b675af51b6) · [JSON](f-astra3-docowl2-attention-profile-20261219.json) · [Swift 1b4c728ec](https://github.com/King-Wood-Shen/ms-swift/commit/1b4c728ecb9b69f715ef6e85f57a1df307c2981a)

原生 278338.0 与 Jittor 278567.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.46.3。Jittor 采样显存峰值为 20,462 MiB，回退 0 次。

使用 AutoTokenizer 和原 DocProcessor。六页全量注意力在 277041.0 显存不足，整塔分批在 278322.0 未通过等价检查。设置 `DOCOWL2_VISION_BATCH_SIZE=4` 后，仅按裁块分批计算 24 层视觉注意力分数、softmax 和与 V 的乘积，投影仍使用完整批次。278327.0 对照第一页 13 个裁块，视觉塔和压缩器输出的最大绝对差均为 0。278510.0 核实六页 78 个裁块的像素和位置哈希一致。Jittor 加载 [einops 适配器](https://github.com/King-Wood-Shen/jittor/commit/c83a849532d834a80c28878cb186b827643224ad)，保留原始模型文件、权重及两轮断言。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
