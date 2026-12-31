# paligemma2-3b-ft-docci-448 · CUDA L1

`tests/test_align/test_template/test_vision.py::test_paligemma2` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [PR #2742](https://github.com/modelscope/ms-swift/pull/2742) · [Jittor](https://github.com/King-Wood-Shen/jittor/commit/2d17831e2c0929b88297926e83b6c683bde31ea4) · [JSON](f-astra3-paligemma2-profile-20261220.json)

原生 281911.0 和 Jittor 281915.0 各使用一张 RTX 4090，均通过原始断言。两端使用 Transformers 4.47.1，核对快照 `0fedaaf81d7501030eba986368b569acfe6a157a` 的 10 个文件及原图。Jittor 回退计数始末均为零。此配置仅计功能验收，固定基线不变。

281911.0 在第八步记录到词元 578 和 56081 的 BF16 分数均为 15.375。此前 279055.0 使用 Transformers 5.13.0 时缺少颜色描述。按断言变更日期选取 4.47.1，保留原模型、输入与完整英文描述断言。此版本是本次验证的配置，上游未提供可核对的同版运行记录。

## CUDA v2 复核

原断言的 275 个字符全文匹配。两端均固定 ff512877，测试脚本运行前后摘要相同。每个 Step 的设备隔离探针在两种可见设备设置下均只见同一张 RTX 4090。[双端回执摘要](vision-version-pairs-20261231.json)覆盖原图、模型清单对应的回执与回复。仅计上述配置一次，保留旧失败，未计模型 L2、训练或性能。
