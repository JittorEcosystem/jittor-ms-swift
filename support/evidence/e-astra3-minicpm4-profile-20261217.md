# MiniCPM4 修复配置验收

`tests/test_align/test_template/test_llm.py::test_minicpm` · `OpenBMB/MiniCPM4-0.5B` · [0b098d80](https://github.com/King-Wood-Shen/ms-swift/commit/0b098d80ad0db418129270639e9b5241473c1a5c)

Jittor 在 cscg-qh09 单张 RTX 4090 上通过 Step 274291.1。默认和 Jinja 模板各执行两轮，第二轮回复相等。官方测试文件、种子 42、温度 0 和 128 token 上限保持不变。插件提供主入口导入和经哈希校验的离线资产。执行前后核验 532 个 Swift 文件，仅 `swift/template/base.py` 与 ff512877 不同。回退计数始终为 0。

原始 273830.0 缺少 generate。采用 Jittor 类元数据修复 24b800ba 后，273907.0 在 Jinja 阶段超时。本次沿用该 Jittor 版本，Swift 仅为 MiniCPM 补齐 BOS 和历史助手回复前的空格。

历史 PyTorch 247885.0 采用另一源码树，仅作参考。该结果只覆盖修复配置的功能断言，不计入固定版本通过数，也不代表跨后端数值或性能对齐。见[设备、回执和原始失败日志摘要](e-astra3-minicpm4-profile-20261217.json)。

PyTorch 单卡对照 `304635.0` 使用相同的修复模板，Swift 和 Jinja 各生成两轮回复，原始断言通过。复用 Jittor `274291.1`。该断言比较同一框架内两种模板的回复，跨框架 L2 尚未验证。固定版 PyTorch `304618.0` 的回复断言失败记录保留。
