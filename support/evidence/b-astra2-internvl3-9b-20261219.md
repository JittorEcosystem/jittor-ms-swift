# OpenGVLab/InternVL3-9B · 限定配置 CUDA L1

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `OpenGVLab/InternVL3-9B` · `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3 · BF16

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278883.0` | cscg-qh06 · 1 × RTX 4090 | 17.808 | `9d46afe4e3b46bef44e653e6b914705219ad545f1273512404b285994fd1092e` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/47ed94595d607460bf0f3c5d0ec88ea5dec080a6) · `278956.0` | cscg-qh06 · 1 × RTX 4090 | 349.358 | `f9acbf20e0662900be27de88df0332cadd6bf97d0f7f228d0e02c32c0bd70b74` |

两端各通过 1 项，均无失败、错误或跳过。每个 Step 分别校验 25 个文件，传输回执与作业匹配。pytest 设置阶段补入脚本入口导入的名称，测试文件摘要保持不变。原例的 Swift 与 Jinja 路径各自执行两轮对话。保留 Jinja 路径的原系统消息、原始 cat.png 校验值和回复相等断言。候选使用 JT_PARA_OPT_LEVEL=4。Flash Attention 未启用，记录到 3696 次无加速后端的 SDPA 调用。

候选在私有 Transformers 副本中用 issubclass 检查模型类，使用 cuBLAS 12.4.5.8 和 cuDNN 9.19.0.56。Jittor 后端回退计数为 0。两端各自的最终回复相同，跨端回复摘要一致。本项未验证逐层数值、质量或默认安装配置。详见[运行凭证](b-astra2-internvl3-9b-20261219.json)。
