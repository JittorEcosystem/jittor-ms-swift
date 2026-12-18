# CodeGeeX4 修复配置验收

`tests/test_align/test_template/test_llm.py::test_codegeex4` · `ZhipuAI/codegeex4-all-9b` · [396f21ce](https://github.com/JittorEcosystem/jittor-ms-swift/commit/396f21ce42e31559d08261745b555b873b08f2f5)

在 Transformers 4.56.2 下用分词器的 TensorType 注解、旧式生成缓存接口和 GLM 旋转位置缓存精度修复。保留 274521.0 在冷编译和推理共用 14 分钟时限时的超时记录。此次外层预算为 24 分钟，pytest 用时 533.83 秒。原例分别运行默认和 Jinja 模板，未断言两者输出相等。

候选端 275342.0 在 cscg-qh04 使用单张 RTX 4090，采样峰值 18564 MiB。核验 18 个文件，JUnit 通过 1 项，回退为零。原生 253960.0 仅作历史对照。此处单列修复配置，固定版及独立数值、性能统计不变。见[设备和文件凭证](e-astra2-codegeex4-profile-20261218.json)。
