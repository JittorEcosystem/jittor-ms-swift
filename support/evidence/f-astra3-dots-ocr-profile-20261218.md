# dots.ocr 修复配置

`tests/test_align/test_template/test_vision.py::test_dots_ocr` · `rednote-hilab/dots.ocr` · [5c876b06c](https://github.com/King-Wood-Shen/jittor/commit/5c876b06c65e555ee386da3efdba528c43e850b9)

使用已核验的 dots-studio/dots.ocr 快照 c0111ce6b。变长注意力将 Q、K、V 转为连续布局后，275670.0 仍在首 token 分叉。275777.0 逐层诊断通过，但视觉块输出存在差异。验收 Step 关闭归约融合，设置 CUBLAS_WORKSPACE_CONFIG 为 `:4096:8`，移除采集钩子，保留原图、提示、生成配置和断言。原生首 token 为 16844，Jittor 为 2，跨后端文本不一致。

原生 Step 275359.0 和 Jittor Step 275802.0 (cscg-qh06, 7002 MiB) 各使用 1 张 RTX 4090，核验 16 个模型文件。两端分别通过 ff512877 原始用例的默认模板与 Jinja 回复相等断言。括号内显存为采样峰值。Jittor 回退 0 次。本项只计独立配置功能通过，固定版、数值和性能统计不变。[设备和文件凭据](f-astra3-dots-ocr-profile-20261218.json)

## CUDA v2 复核

[四份回复摘要](dots-ocr-275802.json)与日志和 JUnit 一一匹配。原生 qh04 和候选 qh06 各用单张 RTX 4090。原测试及两端运行前后的 532 个 Swift 文件均与 ff512877 一致。两端各自的原始回复通过 Swift 与 Jinja 相等断言。原生为 216 字符，候选为 217 字符。候选含“简介”标题，空格和结尾不同。仅作内容复核时去除标题与空白，两端共同正文一致。原断言未做文本归一化。按该配置计一次模板验收，保留跨端首词元和视觉差异。未计模型 L2、训练或性能。
