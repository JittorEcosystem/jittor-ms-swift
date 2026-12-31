# Keye-VL-1_5-8B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_keye_vl_1_5` · [d4e37439c](https://github.com/King-Wood-Shen/jittor/commit/d4e37439c383c42aa25ce241eb411d9bb89cdb99) · [JSON](f-astra3-keye-vl-15-image-profile-20261219.json) · [Swift 3453a0de4](https://github.com/King-Wood-Shen/ms-swift/commit/3453a0de4f97dc034dafd99cdd2b47f2ad6cf21d)

原生 276045.0 与 Jittor 278096.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.52.4。Jittor 采样显存峰值为 17,668 MiB，回退 0 次。

原生端使用 ff512877。Jittor 端复用 Keye 加载器修复，在加载完成后设置 `KEYE_VISION_SDPA=1`，同时启用即时执行并关闭可选 FlashAttention。两端均通过单图 Swift 模板的前 200 字符原断言。另核对完整回复，两端 636 个字符逐字一致，已记录文本 SHA-256。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 限定配置

候选使用视觉 SDPA，单图前 200 字符与原断言一致。测试脚本沿用 ff512877。原生 Swift 为 ff512877，候选为 3453a0de。候选的 532 份源码记录中仅 `model/models/mllm.py` 与基准有差异。[双端复核](vision-loader-pairs-20261231.json)记录了文件摘要和请求回执。仅验收上述修复配置一次。保留旧失败，不外推至未修改的加载器，不计模型 L2、训练或性能。
