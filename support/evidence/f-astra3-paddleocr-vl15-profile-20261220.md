# PaddleOCR-VL-1.5 · CUDA L1

`tests/test_align/test_template/test_vision.py::test_paddle_ocr_1_5` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #7979](https://github.com/modelscope/ms-swift/pull/7979) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/a69f97bcef23e5df27856bfb56b6ce4558ee1b4e) · [JSON](f-astra3-paddleocr-vl15-profile-20261220.json)

原生 281891.0 和 Jittor 282659.0 各使用一张 RTX 4090，均通过原始断言。两端使用 Transformers 5.0.0，核对快照 `3d448f6ee27cc953aa65182c70ef040ac5cdbdd3` 的 16 个文件及原图。Jittor 回退计数始末均为零。此配置仅计功能验收，固定基线不变。

281877.0 使用 Transformers 5.7.0 时在 PEFT 前生成下划线标记。5.0.0 对照的输入词元、像素和可比视觉层输出均相同。位置编码输入不同，首个语言层出现差异，生成第 58 步从 93980 改为 1206。Jittor 兼容层补充了 torch.types._dtype 类型别名。版本按上游断言引入日期筛选，仅说明本次实测配置。282562.0 的位置插值尺寸为两个整型标量张量，兼容层在调用原生插值前将其转换为整数。

## CUDA v2 复核

原断言的 453 个字符全文匹配。两端均固定 ff512877，测试脚本运行前后摘要相同。每个 Step 的设备隔离探针在两种可见设备设置下均只见同一张 RTX 4090。[双端回执摘要](vision-version-pairs-20261231.json)覆盖原图、模型清单对应的回执与回复。仅计上述配置一次，保留旧失败，未计模型 L2、训练或性能。
