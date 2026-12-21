# Skywork-o1-Open-Llama-3.1-8B · CUDA L1 / L2

`tests/test_align/test_template/test_llm.py::test_skywork_o1` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_template/test_llm.py) · [JSON](a-astra2-skywork-o1-20261221.json)

在 qh04 同一张 RTX 4090 上，PyTorch 2.13.0+cu130 原生 `284545.0` 与 Jittor 2.0.2 候选 `284545.1` 均通过官方原例，JUnit 各一项。两端使用 Transformers 4.51.3，共用原生步骤传入并核验的 13 个文件，模型版本 `66e84281bc81615126d6ec7c1324c2adfcac5d2d`。

Swift 模板的 160 个输入 token、128 个生成 token 和回复摘要一致。逐步读取生成处理前最后位置的 BF16 分数，转换为 FP32 后核验 128 × 128,256 个有限值。绝对与相对容差均为 0.01，16,416,768 个值逐个相等。候选使用隔离的 cuBLAS 12.4、cuDNN 9.19 和预编译 FlashAttention，注意力命中 4,096 次，无缺失，后端零回退。

旧步骤 `280098.0` 的父作业因扩展摘要变化失败。本次两份扩展和 19 份元数据的运行前后摘要一致。仅登记该配置的原例执行与数值对齐，未评估数学答案质量、长上下文或性能。固定版完整验收计数不变。

[同卡 L4 实测](a-astra2-skywork-o1-l4-20261221.md)
