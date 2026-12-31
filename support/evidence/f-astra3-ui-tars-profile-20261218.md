# UI-TARS-2B-SFT 修复配置

`tests/test_align/test_template/test_vision.py::test_ui_tars` · `bytedance-research/UI-TARS-2B-SFT` · [835fcbf1b](https://github.com/King-Wood-Shen/jittor/commit/835fcbf1b9a253a4ea2850cdb42cdc7e02d4174c)

两端均使用 Transformers 5.13.0 和原始 agent.png。275461.0 在旋转位置编码初始化时向 meta 设备复制了实数标量，275478.0 在克隆尚未分配存储的缓冲区时失败。修复让无梯度浮点张量在标量除法、反向乘方及克隆中保留元数据。275547.0 通过克隆对照后推理超时，275619.0 使用独立 FlashAttention 编译缓存完成。此用例检查两次回复是否一致，未执行界面操作。

原生 Step 275432.0 和 Jittor Step 275619.0 (cscg-qh04, 5500 MiB) 各使用 1 张 RTX 4090，核验 14 个模型文件。两端分别通过 ff512877 原始用例的默认模板与 Jinja 回复相等断言。括号内显存为采样峰值。Jittor 回退 0 次。本项只计独立配置功能通过，固定版、数值和性能统计不变。[设备和文件凭据](f-astra3-ui-tars-profile-20261218.json)

## CUDA v2 复核

[输入与回复核验](ui-tars-input-rotary-20261230.json)覆盖两端默认模板及 Jinja。双端各用 qh04 一张 RTX 4090，运行前后 532 个 Swift 文件及原测试文件均与 ff512877 一致。原图相同，四份回复均在第 75 个词元结束，点击位置为 (246, 113)。仅按原回复相等断言验收一次。未执行界面操作。保留离线语言频率 1 ULP 差异和历史失败，未计模型分数、训练或性能。
