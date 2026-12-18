# MiMo-7B-RL-0530 修复配置验收

`tests/test_align/test_template/test_llm.py::test_mimo` · `XiaomiMiMo/MiMo-7B-RL-0530` · [b610b757](https://github.com/JittorEcosystem/jittor-ms-swift/commit/b610b757760e356ec629ec9ff9fe7c15bfdaedec)

274083.0 的两种模板使用了相同的首轮输入，第 105 个生成 token 首次不同。本配置保留 BF16 主体，输出投影的输入和权重转为 FP32。512 次投影中，第 105 次和第 361 次的首选均为 102130，次选均为 87267，分差约为 0.054 和 0.059。两个分数仍有差异。默认和 Jinja 模板的第二轮回复通过原始相等断言。

候选端 275377.0 在 cscg-qh04 使用单张 RTX 4090，采样峰值 18076 MiB。核验 18 个文件，JUnit 通过 1 项，回退为零。原生 253602.0 仅作历史对照。此处单列修复配置，固定版及独立数值、性能统计不变。见[设备和文件凭证](e-astra2-mimo-profile-20261218.json)。
