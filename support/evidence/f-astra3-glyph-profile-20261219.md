# Glyph 独立配置验收

`tests/test_align/test_template/test_vision.py::test_glyph` · [3ac24a2ed](https://github.com/King-Wood-Shen/jittor/commit/3ac24a2ed0b341789d9d31b9af44aab3a915daa2) · [JSON](f-astra3-glyph-profile-20261219.json) · [Swift 3376bb253](https://github.com/King-Wood-Shen/ms-swift/commit/3376bb253227dd74ca1cb952cf5e1f66beb0aefe)

原生 277580.0 与 Jittor 277890.0 各使用 1 张 RTX 4090，均通过 ff512877 原始用例。两端使用相同的模型快照和媒体文件，Transformers 版本为 4.57.6。Jittor 采样显存峰值为 20,620 MiB，回退 0 次。

原版 277520.0 的 Swift 和 Jinja 输入分别为 1750 和 1751 个词元。独立配置 3376bb253 在禁用思考时按分词器模板补齐用户末尾的 /nothink。两端的双图输入各含一次该标记，两套模板的输入词元一致。Jittor 3ac24a2ed 支持整数张量重复次数、边界填充的二维双三次采样，并让索引拼接的临时张量跟随输入设备。关闭可选 FlashAttention。两端分别满足原有的 Swift 与 Jinja 回复相等断言。跨框架的描述措辞不同，仅登记该配置的原例功能通过。

本次仅验收该配置的功能，固定版本计数不变。跨框架数值和性能仍待验证。

## CUDA v2 限定配置

禁用思考时按分词器补齐一次 /nothink。两端各自的双图模板回复相等，跨端措辞不同。测试脚本沿用 ff512877。原生 Swift 为 3376bb25，候选为 3376bb25。候选的 532 份源码记录中仅 `template/templates/glm.py` 与基准有差异。[双端复核](vision-loader-pairs-20261231.json)记录了文件摘要和请求回执。仅验收上述修复配置一次。保留旧失败，不外推至未修改的模板，不计模型 L2、训练或性能。
