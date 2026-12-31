# DeepSeek-R1-Distill-Qwen-7B · test_tool.py · CUDA L1

## CUDA v2 · 已提供天气结果的回复

仅验收 Jinja 适配后的原例。工具请求已指定 get_current_weather、北京和摄氏度，随后提供成功结果。两端均正确回复北京 25°C、局部多云。没有自主选择工具、执行外部调用、训练、恢复或性能要求。

原生和候选的原始 pytest 均通过。后续 [FlashAttention 数值补测](r1-tool-l2-317722.md) 复用同一原生数据，340 项状态、105 个输入词元、38 个生成词元和 5,778,432 个有限分数一致。保留下文初版候选的数值失败。默认缺失映射的配置仍未通过。

## 历史运行

`tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_tool.py#L62) · [9cdfcf6](https://github.com/JittorEcosystem/jittor-ms-swift/tree/9cdfcf6e12d9b15ef8aa436e3bd7d9546c66c1c6/tools/unit_cuda_mac2/r1_tool) · [JSON](a-r1-tool-profile-313336.json)
原生 313335.0 用时 50 秒，Jittor 313336.0 用时 13 分 59 秒。两端在 qh08 同一张 RTX 4090 上分时运行，均以 0:0 退出，JUnit 各通过一项且无跳过。候选零回退。

原工具测试预先提供北京天气调用和结果，没有回复断言。278829.0 和 278830.0 在 Swift 缺少 deepseek_r1 工具模板映射时失败。本次使用 Transformers 4.56.2、模型 5b24680 和原分词器 Jinja 模板。两端传入原消息和工具定义，该模板不会另行序列化工具定义。105 个输入词元与分词器直接渲染的结果一致。保留温度 0 和 512 个词元上限。两端均回答北京 25°C、局部多云。仅验证已给工具结果的回复，未验证自主选择或执行工具。

340 项参数和缓冲区完全一致。两端各生成 38 个词元，第 3 个词元开始不同。同前缀 3 步共 456,192 个分数，按绝对和相对容差各 0.01 有 385,930 个超差，最大绝对差 0.4609375。仅修复配置功能通过，L2 未通过，不计固定版完整验收。
