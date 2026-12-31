# ChatGLM4 修复配置验收

## 固定源码的模板验收

[原生和候选回执](chatglm4-native-324054.json) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04)。各用一张 RTX 4090。双端原始 pytest 均通过 Swift 与 Jinja 的第二轮相等断言，候选回退为零。原生沿用模型自行创建的元组 KV 缓存，候选沿用单独登记的 BF16 配置。两端均回复问候，并在未收到实际图片时请求图片描述。默认模板和 Jinja 各自的第二轮回复满足同端相等断言。跨后端第二轮措辞和分数不同。 原例只断言文本一致性，无训练、恢复或性能要求。本次只登记模板功能，不新增数值或性能通过记录。

## 历史记录

`tests/test_align/test_template/test_llm.py::test_chatglm4` · `ZhipuAI/glm-4-9b-chat` · [530dfd4b](https://github.com/JittorEcosystem/jittor-ms-swift/commit/530dfd4bd20cfd4376d7a23a621559d3f3277fc2)

同一模型在 274489.0 的第二轮输入一致，第 32 个生成 token 不同。本次沿用 [3ebc4b0](https://github.com/JittorEcosystem/jittor-ms-swift/commit/3ebc4b07462bc56b5f4c29c5810dfc9b22ed9cf8) 的旧式生成接口和旋转位置缓存修复，输出层以 FP32 投影。两种模板各 55 次投影，首选 token 逐项相同。第 48 和 103 次投影均将 100000 排在 106016 前，分差约 0.020 和 0.060。第二轮回复通过原相等断言。

候选端 275416.0 在 cscg-qh04 使用单张 RTX 4090，采样峰值 20910 MiB。核验 24 个文件，JUnit 通过 1 项，回退为零。原生 254001.0 仅作历史对照。此处单列修复配置，固定版及独立数值、性能统计不变。见[设备和文件凭证](e-astra2-chatglm4-profile-20261218.json)。
