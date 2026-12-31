# Keye-VL-8B-Preview 独立配置验收

`tests/test_align/test_template/test_vision.py::test_keye_vl` · [d4e37439c](https://github.com/King-Wood-Shen/jittor/commit/d4e37439c383c42aa25ce241eb411d9bb89cdb99) · [JSON](f-astra3-keye-vl-profile-20261219.json) · [Swift 3453a0de4](https://github.com/King-Wood-Shen/ms-swift/commit/3453a0de4f97dc034dafd99cdd2b47f2ad6cf21d)

原生 277854.0 与 Jittor 277911.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.52.4。Jittor 采样显存峰值为 18,492 MiB，回退 0 次。

原版 277787.0 和首次配置 277816.0 均在显式构造双图注意力矩阵前由显存保护停止。原生与候选均启用 KEYE_VISION_SDPA=1，经 3453a0d 在模型加载后仅设置视觉塔的 SDPA。Jittor 关闭可选 FlashAttention，使用 lazy_execution=0。此前 277891.0 延迟执行的两次回复从第 124 个字符开始不同。本次两端四次输入词元一致，每个框架内 Swift 与 Jinja 回复相同，通过官方断言。跨框架措辞仍不同。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 限定配置

双图视觉 SDPA。两端分别通过默认模板与 Jinja 相等断言，均区分小猫和羊群，跨端措辞不同。测试脚本沿用 ff512877。原生 Swift 为 3453a0de，候选为 3453a0de。候选的 532 份源码记录中仅 `model/models/mllm.py` 与基准有差异。[双端复核](vision-loader-pairs-20261231.json)记录了文件摘要和请求回执。仅验收上述修复配置一次。保留旧失败，不外推至未修改的加载器，不计模型 L2、训练或性能。
