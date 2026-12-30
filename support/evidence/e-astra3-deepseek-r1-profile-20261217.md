# DeepSeek-R1-Distill 修复配置验收

`tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` · [94d6e214](https://github.com/King-Wood-Shen/ms-swift/commit/94d6e214780fc87483203d66a5541e1ce52aabaf)

Jittor 在 cscg-qh09 单张 RTX 4090 上通过 Step 274291.0。默认和 Jinja 模板各执行两轮，第二轮回复相等。官方测试文件、种子 42、温度 0 和 128 token 上限保持不变。插件提供主入口导入和经哈希校验的离线资产。执行前后核验 532 个 Swift 文件，仅 `swift/template/base.py` 与 ff512877 不同。回退计数始终为 0。

273882.1 因离线插件记录的源码哈希过期而中断。更正后，273956.0 的 Jinja 历史多出两个换行，第二轮回复不等。本次仅去除 DeepSeek R1 历史中思考块后的前导换行。

历史 PyTorch 249432.0 采用另一源码树，仅作参考。该结果只覆盖修复配置的功能断言，不计入固定版本通过数，也不代表跨后端数值或性能对齐。见[设备、回执和原始失败日志摘要](e-astra3-deepseek-r1-profile-20261217.json)。
