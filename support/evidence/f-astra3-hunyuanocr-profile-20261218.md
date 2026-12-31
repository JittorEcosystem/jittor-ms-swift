# HunyuanOCR 修复配置

`tests/test_align/test_template/test_vision.py::test_hunyuan_ocr` · `Tencent-Hunyuan/HunyuanOCR` · [ea0f1ac21](https://github.com/King-Wood-Shen/jittor/commit/ea0f1ac21a91a469cf8a023b9df1e918c4924750)

275349.0 在双线性插值时将两个缩放系数当作单个整数处理，触发 TypeError。修复在四维输入上分别保留高度和宽度的采样比例。275392.0 保存原生参考，275397.0 的 18 组前向与梯度张量对照及 6 个回归测试通过，随后官方用例超时。275444.0 单独完成官方用例。

原生 Step 275348.0 和 Jittor Step 275444.0 (cscg-qh06, 4632 MiB) 各使用 1 张 RTX 4090，核验 10 个模型文件。两端分别通过 ff512877 原始用例的默认模板与 Jinja 回复相等断言。括号内显存为采样峰值。Jittor 回退 0 次。本项只计独立配置功能通过，固定版、数值和性能统计不变。[设备和文件凭据](f-astra3-hunyuanocr-profile-20261218.json)

## CUDA v2 复核

[四份回复摘要](hunyuanocr-275444.json)与原日志、JUnit 对应。两端运行前后的 532 个 Swift 文件及测试脚本均与 ff512877 一致，使用同一张 ocr.png 和 BF16 模型。原生 qh04 与候选 qh06 的默认模板及 Jinja 回复均为相同的 266 字。仅将此配置计入原文本断言验收一次。原例没有分数、训练、恢复或性能要求，未计 L2、L3、L4。上文保留修复前记录及当时统计。
