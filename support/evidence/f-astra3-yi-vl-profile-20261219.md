# Yi-VL-6B 独立配置验收

`tests/test_align/test_template/test_vision.py::test_yi_vl` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9) · [JSON](f-astra3-yi-vl-profile-20261219.json) · [Swift dc3048aa9](https://github.com/King-Wood-Shen/ms-swift/commit/dc3048aa933f9471e1fa0881460574c3bfcf5341)

原生 276962.0 与 Jittor 277438.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.48.3。Jittor 采样显存峰值为 13,674 MiB，回退 0 次。

原生 276924.0 在加载器传入 model_kwargs 时失败。两端使用 dc3048aa9 接收并转发该参数，Yi 仓库固定为 f73194cc16。多次编译 FlashAttention 超时后，Jittor 关闭可选扩展，使用 CUDA SDPA。默认模板先问候，再携带对话历史识别猫图，两端两轮生成文本逐字一致。第二轮均重复“很可爱”。官方用例没有文本断言，也没有调用 Jinja。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。
