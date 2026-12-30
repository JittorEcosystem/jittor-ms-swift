# Llama-3.2-3B-Instruct · CUDA L2

`tests/test_align/test_template/test_agent.py::test_llama3` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_template/test_agent.py) · [JSON](g-astra2-llama3-agent-l2-20261221.json)

原生 PyTorch 2.11.0+cu130 `284173.0` 与候选 Jittor 2.0.2 `286139.0` 各用一张 RTX 4090。两端使用 Transformers 4.48.3，逐件核验同一版模型的 9 个文件。每端 JUnit 均记录一个官方用例通过，未跳过。

两轮生成分别覆盖 26 和 78 步。输入与生成的词元 ID 一致，逐步比较 128,256 个词表分数，13,338,624 个值全部相等。绝对和相对容差均为 0.01。

`286099.0` 重建并验证 FlashAttention，候选运行前后 21 份文件的摘要一致。注意力命中 2,912 次，后端零回退。结果仅覆盖这一配置。两端运行在不同节点，未计入性能验收。

[同卡 L4 实测](g-astra2-llama3-agent-l4-20261221.md)
