# CodeGeeX4 修复配置验收

## CUDA v2 · 限定配置模板验收

[固定源码回执](codegeex4-312409.json)记录了原生 312408.0 和候选 312409.0。两端均在 qh04 独占一张 4090，使用 Transformers 4.56.2 旧缓存兼容入口，候选使用预编译 FlashAttention 和分词器注解修复。两份 JUnit 均通过，候选回退为零。四次请求输入相同。默认模板均问候并在没有附件时请用户提供图片描述。Jinja 均问候并解释 HTML 图片标签，示例使用 img，两端末句均在 128 词元处截断。原例分别调用两个模板，没有跨模板相等断言。

仅核验两种模板的双轮处理。默认模板第二轮措辞不同，第 8 个词元分歧。284 项状态中旋转频率缓冲区不同。两端逐步检查分数有限性，下方独立分数对照仍未通过。 本项没有训练、恢复或性能要求。仅计原例功能，不新增数值 L2。

## 历史记录

`tests/test_align/test_template/test_llm.py::test_codegeex4` · `ZhipuAI/codegeex4-all-9b` · [396f21ce](https://github.com/JittorEcosystem/jittor-ms-swift/commit/396f21ce42e31559d08261745b555b873b08f2f5)

在 Transformers 4.56.2 下用分词器的 TensorType 注解、旧式生成缓存接口和 GLM 旋转位置缓存精度修复。保留 274521.0 在冷编译和推理共用 14 分钟时限时的超时记录。此次外层预算为 24 分钟，pytest 用时 533.83 秒。原例分别运行默认和 Jinja 模板，未断言两者输出相等。

候选端 275342.0 在 cscg-qh04 使用单张 RTX 4090，采样峰值 18564 MiB。核验 18 个文件，JUnit 通过 1 项，回退为零。原生 253960.0 仅作历史对照。此处单列修复配置，固定版及独立数值、性能统计不变。见[设备和文件凭证](e-astra2-codegeex4-profile-20261218.json)。
