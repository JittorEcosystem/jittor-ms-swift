# InternLM2.5-1.8B-Chat 双模板推理

`tests/test_align/test_template/test_llm.py::test_internlm2` 使用原模型 `Shanghai_AI_Laboratory/internlm2_5-1_8b-chat`。复用 PyTorch 249293.0，Jittor 274141.0 在单张 RTX 4090 上通过。两个 Step 均为 COMPLETED 0:0，JUnit 各通过 1 项，无跳过。Jittor 的回退计数始终为 0，执行前后 Swift 源码摘要一致。

pytest 插件补齐脚本主入口导入，并将原模型 ID 指向校验过大小与 SHA256 的 15 个共享文件。默认和 Jinja 模板各执行两轮，保留种子 42、温度 0 和 128 token 上限。原例没有回复相等、训练或性能断言，完整验收仅覆盖 CUDA L1 功能，不增加 L2 至 L4。验收依据为独立 Step，批作业中其他节点的结果另计。见[设备和回执摘要](e-astra3-internlm2-20261217.json)。

原生与候选测试文件的导入位置不同，测试函数和推理辅助函数的语法树一致。274001.0 遇到分词器转换错误，274096.0 在动态缓存返回 −1 时将 103 位掩码裁成 102 位。通过配置使用原生环境的 SentencePiece 0.2.0 和 Transformers 4.48.3，后者用 None 表示动态缓存无长度上限。
