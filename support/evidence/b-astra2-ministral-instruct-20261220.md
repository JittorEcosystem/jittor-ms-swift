# mistralai/Ministral-3-8B-Instruct-2512-BF16 · 限定配置 CUDA L1

`tests/test_align/test_template/test_vision.py::test_mistral_2512` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `mistralai/Ministral-3-8B-Instruct-2512-BF16` · `0dbf3b5c2779c80c50eea4d76fe65d805ab0021e` · Transformers 5.7.0

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278995.0` | cscg-qh04 · 1 × RTX 4090 | 18.718 | `8b89c3061d6865681f26e955a86f11582956ac9a1aa55d252625e245f9b7dfda` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/a4d20e297f3d92814ee719243273706f8b8ddfa4) · `279809.0` | cscg-qh04 · 1 × RTX 4090 | 581.542 | `54a35bc2a66f6c22e3598612acb46a86256be8c7a8c5709651e8732c7b284f18` |

两端各通过 1 项，均无失败、错误或跳过。每个 Step 分别校验 18 个文件，传输回执与作业匹配。pytest 设置阶段补入脚本入口导入的名称，测试文件摘要保持不变。两端均满足原例指定的前 256 个字符。原始 cat.png 校验通过。候选将分组尺寸转为元组，验证了 3,136 个图像位置编号，推理前全部 531 个参数张量均位于 cuda:0。

候选在私有 Transformers 副本中用 issubclass 检查模型类，使用 cuBLAS 12.4.5.8 和 cuDNN 9.19.0.56。Jittor 后端回退计数为 0。跨端完整回复摘要一致。本项未验证逐层数值、质量或默认安装配置。详见[运行凭证](b-astra2-ministral-instruct-20261220.json)。

候选 `291972.0` 将模板日期固定为原生 `280659.0` 的 2026-12-20，输入摘要一致。拆开 YaRN 的两次乘法后使用 FlashAttention，首步 131,072 个分数全部相同。与 `281032.0` 对比，148 个预填充检查点中仅两个逆频率缓冲区摘要不同。128 个生成词元一致，但从第 2 步起共 2,678,239 个分数超差，最大绝对误差 0.25。 原断言通过，后端回退为零，L2 未通过。 [JSON](b-astra2-ministral-decode-20261223.json)

候选 `292558.0` 全词表分数逐值一致，已通过[限定配置 CUDA L2](b-astra2-ministral-instruct-l2-20261223.md)。
