# mistralai/Ministral-3-8B-Reasoning-2512 · 限定配置 CUDA L1

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `mistralai/Ministral-3-8B-Reasoning-2512` · `4179ed6cfd6bf1a91c40345e248b4c4678fcac93` · Transformers 5.7.0

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278996.0` | cscg-qh04 · 1 × RTX 4090 | 19.497 | `f3a09eb95f24171c07dcfcb1f958c90b6514cfad844d1d4a109878114780d692` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/a4d20e297f3d92814ee719243273706f8b8ddfa4) · `279927.0` | cscg-qh04 · 1 × RTX 4090 | 157.496 | `8e42a6a52fb8947e3c986980f33cb9a9d2ca285bda515bd880b7c509a716f9e5` |

两端各通过 1 项，均无失败、错误或跳过。每个 Step 分别校验 18 个文件，传输回执与作业匹配。pytest 设置阶段补入脚本入口导入的名称，测试文件摘要保持不变。两端分别执行 Swift 和 Jinja 路径，各自通过原例前 256 个字符相等的断言。候选 279847.0 在相同输入的第 21 个生成 token 出现分歧。本次启用 CUDA_LAUNCH_BLOCKING=1 和 CUBLAS_WORKSPACE_CONFIG=:4096:8，逐步同步读取输出层摘要。两路均生成 128 个 token，第 21 步的 1046 和 1321 得分同为 22.625。未确认非同步配置的稳定性。原始 cat.png 校验通过。候选将分组尺寸转为元组，验证了 3,136 个图像位置编号，推理前全部 531 个参数张量均位于 cuda:0。

候选在私有 Transformers 副本中用 issubclass 检查模型类，使用 cuBLAS 12.4.5.8 和 cuDNN 9.19.0.56。Jittor 后端回退计数为 0。跨端完整回复摘要不同。本项未验证逐层数值、质量或默认安装配置。详见[运行凭证](b-astra2-ministral-reasoning-20261220.json)。
