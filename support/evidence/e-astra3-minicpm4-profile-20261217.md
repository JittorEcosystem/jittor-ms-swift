# MiniCPM4 修复配置验收

## MiniCPM4 修复模板的 CUDA v2 验收

[原生和候选回执](minicpm-native-324267.json) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09)。各用一张 RTX 4090。双端原始 pytest 均通过 Swift 与 Jinja 的回复相等断言，候选回退为零。双端复用相同的 13 份模型文件与 532 份 Swift 文件。测试文件保持 ff512877 原文，Swift 仅修改 template/base.py 的起始词元和历史助手消息空格。原生 304618.0 在未修复模板上失败，304635.0 直接调用提取的函数。本次原生 pytest 的四次回复与 304635.0 一致。两端首轮问候一致，第二轮仅收到文字 `<image>这是什么`，没有图片附件，均要求补充信息，措辞不同。 原例只断言文本一致性，无训练、恢复或性能要求。本次只登记模板功能，不新增数值或性能通过记录。

## 历史记录

`tests/test_align/test_template/test_llm.py::test_minicpm` · `OpenBMB/MiniCPM4-0.5B` · [0b098d80](https://github.com/King-Wood-Shen/ms-swift/commit/0b098d80ad0db418129270639e9b5241473c1a5c)

Jittor 在 cscg-qh09 单张 RTX 4090 上通过 Step 274291.1。默认和 Jinja 模板各执行两轮，第二轮回复相等。官方测试文件、种子 42、温度 0 和 128 token 上限保持不变。插件提供主入口导入和经哈希校验的离线资产。执行前后核验 532 个 Swift 文件，仅 `swift/template/base.py` 与 ff512877 不同。回退计数始终为 0。

原始 273830.0 缺少 generate。采用 Jittor 类元数据修复 24b800ba 后，273907.0 在 Jinja 阶段超时。本次沿用该 Jittor 版本，Swift 仅为 MiniCPM 补齐 BOS 和历史助手回复前的空格。

历史 PyTorch 247885.0 采用另一源码树，仅作参考。该结果只覆盖修复配置的功能断言，不计入固定版本通过数，也不代表跨后端数值或性能对齐。见[设备、回执和原始失败日志摘要](e-astra3-minicpm4-profile-20261217.json)。

PyTorch 单卡对照 `304635.0` 使用相同的修复模板，Swift 和 Jinja 各生成两轮回复，原始断言通过。复用 Jittor `274291.1`。该断言比较同一框架内两种模板的回复，跨框架 L2 尚未验证。固定版 PyTorch `304618.0` 的回复断言失败记录保留。
