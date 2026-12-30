# glm-edge-1.5b-chat 双模板推理

`tests/test_align/test_template/test_llm.py::test_glm_edge` 使用原模型 `ZhipuAI/glm-edge-1.5b-chat`。复用 PyTorch 247863.0，Jittor 273882.3 在单张 RTX 4090 上通过。两个 Step 均为 COMPLETED 0:0，JUnit 各通过 1 项，无跳过。Jittor 的回退计数始终为 0，执行前后 Swift 源码摘要一致。

pytest 插件补齐脚本主入口导入，并将原模型 ID 指向校验过大小与 SHA256 的 10 个共享文件。默认和 Jinja 模板各执行两轮，保留种子 42、温度 0 和 128 token 上限。原例没有回复相等、训练或性能断言，完整验收仅覆盖 CUDA L1 功能，不增加 L2 至 L4。验收依据为独立 Step，批作业中其他节点的结果另计。见[设备和回执摘要](e-astra3-glm-edge-20261217.json)。
