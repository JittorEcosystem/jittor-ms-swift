# Mini-InternVL 4B Phi-3 · L2

`tests/test_align/test_template/test_vision.py::test_internvl2_phi3`

独立 eager 配置通过官方测试。默认与 Jinja 模板各完成纯文本和带图生成，依次生成 21、104、21、128 个词元。官方节点没有固定字符串断言。输入和生成的词元 ID 完全一致，274 步形状为 [1, 32020] 的 FP32 分数逐位相同。

归档 269091.0 的原生采集与无采集对照均通过。该 Step 因旧候选的采集方式改变生成结果而整体失败。本次只复用经核验的原生阶段。279445.0 在采样时保留张量引用，采样结束后才读取数值。279549.0 不采集分数，复现四次生成结果并核对全部 541 个参数，共 4,146,855,936 个值，转为 FP32 后哈希一致。

每步使用一张 RTX 4090。两次新作业的可见性检查均在各自步内返回同一张卡的 UUID。累计回退终值均为零，由单调性推得初值为零。固定基线计数不变。

`CUDA 13, BF16, Phi3Attention eager, vision flash disabled`

[ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py) · [8f5eb88d2](https://github.com/King-Wood-Shen/jittor/commit/8f5eb88d2c51c84e08aeb154c9071403cadaa96b) · [JSON](f-astra3-mini-internvl4b-phi3-profile-20261220.json) · [L1](b-mini4b-phi3-original-l1-20261210.md)
