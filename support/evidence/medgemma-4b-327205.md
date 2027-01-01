# MedGemma 4B 文本模板替代核查

原例 `tests/test_align/test_template/test_llm.py::test_medgemma3` 使用 `google/medgemma-27b-text-it`。仅权重就超过单张 24 GiB 显卡容量。本次在测试副本中只将模型改为 `google/medgemma-4b-it`，保留文本输入、温度 0、128 个生成词元上限和原相等断言。

原生 PyTorch 327142.0 和 Jittor 327205.0 各使用一张 RTX 4090。两端分别校验相同的 16 个文件，各通过一个 JUnit 用例。Swift 与 Jinja 在两端的四份回复均为 579 个字符，UTF-8 摘要一致。候选后端回退计数为零。

回复结束于未完成的列表项。这里只记录模板一致性，未核验回答质量、分数或中间张量。27B 原例仍待验收，官方统计不变。[脱敏记录](medgemma-4b-327205.json)
