# GLM-OCR · CUDA L1

`tests/test_align/test_template/test_vision.py::test_glm_ocr` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #8021](https://github.com/modelscope/ms-swift/pull/8021) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/fe4720272f86d020f37cfa4b1204bccb90b36578) · [JSON](f-astra3-glm-ocr-profile-20261220.json)

原生 281890.0 和 Jittor 282807.0 各使用一张 RTX 4090，均通过原始断言。两端使用 Transformers 5.1.0，核对快照 `d59244b71518e9df91ac8437ccb34fce852c2c07` 的 8 个文件及原图。Jittor 回退计数始末均为零。此配置仅计功能验收，固定基线不变。

281878.0 使用 Transformers 5.7.0 时换行与原文不一致。改用 5.1.0 后，词元、像素及可比视觉层输出与 5.7.0 一致，位置输入处理不同，首个语言层出现差异，生成第 29 步分叉。Jittor 兼容层补充了 torch.types._dtype 类型别名。版本按上游断言引入日期筛选，仅说明本次实测配置。282561.0 缺少 torch._check_with，补齐布尔检查及延迟求值的报错消息。282667.0 在堆叠位置索引时出现设备冲突。拼接缓冲区改为跟随输入显式指定的后端。282713.0 在冷编译后超时，282792.0 进一步定位到 torch.cat 快速路径，修正后复测通过。

## CUDA v2 复核

原断言的 424 个字符全文匹配。两端均固定 ff512877，测试脚本运行前后摘要相同。每个 Step 的设备隔离探针在两种可见设备设置下均只见同一张 RTX 4090。[双端回执摘要](vision-version-pairs-20261231.json)覆盖原图、模型清单对应的回执与回复。仅计上述配置一次，保留旧失败，未计模型 L2、训练或性能。
