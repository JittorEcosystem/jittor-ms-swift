# mistralai/Ministral-3-8B-Reasoning-2512 · 限定配置 CUDA L1

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `mistralai/Ministral-3-8B-Reasoning-2512` · `4179ed6cfd6bf1a91c40345e248b4c4678fcac93` · Transformers 5.7.0

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278996.0` | cscg-qh04 · 1 × RTX 4090 | 19.497 | `f3a09eb95f24171c07dcfcb1f958c90b6514cfad844d1d4a109878114780d692` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/a4d20e297f3d92814ee719243273706f8b8ddfa4) · `279927.0` | cscg-qh04 · 1 × RTX 4090 | 157.496 | `8e42a6a52fb8947e3c986980f33cb9a9d2ca285bda515bd880b7c509a716f9e5` |

两端各通过 1 项，均无失败、错误或跳过。每个 Step 分别校验 18 个文件，传输回执与作业匹配。pytest 设置阶段补入脚本入口导入的名称，测试文件摘要保持不变。两端分别执行 Swift 和 Jinja 路径，各自通过原例前 256 个字符相等的断言。候选 279847.0 在相同输入的第 21 个生成 token 出现分歧。本次启用 CUDA_LAUNCH_BLOCKING=1 和 CUBLAS_WORKSPACE_CONFIG=:4096:8，逐步同步读取输出层摘要。两路均生成 128 个 token，第 21 步的 1046 和 1321 得分同为 22.625。未确认非同步配置的稳定性。原始 cat.png 校验通过。候选将分组尺寸转为元组，验证了 3,136 个图像位置编号，推理前全部 531 个参数张量均位于 cuda:0。

候选在私有 Transformers 副本中用 issubclass 检查模型类，使用 cuBLAS 12.4.5.8 和 cuDNN 9.19.0.56。Jittor 后端回退计数为 0。跨端完整回复摘要不同。本项未验证逐层数值、质量或默认安装配置。详见[运行凭证](b-astra2-ministral-reasoning-20261220.json)。

## 第 56 步首次生成不同 token

复核原生 `281257.0` 和同步候选 `279927.0` 的归档结果。每个 Step 使用一张 RTX 4090。Swift 与 Jinja 两套模板的 942 个输入 ID 和前 55 个生成 ID 均跨端一致。第 21 步，1046 和 1321 同为 22.625，两端均选 1046。第 56 步，原生对 29025、3435 的打分分别为 15.75、15.6875，候选分别为 15.6875、15.75，排序反转。候选仅留存每步前两名的分数和全词表摘要，无法据此判定全词表 L2。 [JSON](b-astra2-ministral-first-difference-20261221.json)

新候选 `284606.0` 在一张 RTX 4090 上通过原断言，后端零回退。复用原生 `281257.0`，两套模板均再次在第 56 步分叉。每套模板只比较上下文一致的前 56 步，共 7,340,032 个分数。绝对和相对容差均为 0.01，Swift 有 1,446,678 个分数超差，Jinja 有 1,527,477 个，最大绝对误差均为 0.46875。保留 L1，L2 未通过。 [JSON](b-astra2-ministral-paired-20261221.json)

在一张 RTX 4090 上，候选 `291345.0` 使用 CUTLASS 视觉注意力、FP32 图像分块卷积与自定义 RMS 归约。原断言通过，后端回退为零。相对原生 `281257.0`，两套模板均在第 56 步首次生成不同词元。每套模板的前 7,340,032 个同上下文分数中，Swift 有 1,267,261 个超差，Jinja 有 1,170,389 个超差，最大绝对误差均为 0.1875。候选两模板输入相同，第一步分数完全一致，第二步已有 117,046 个分数不同。保留 L1，L2 未通过。 [JSON](b-astra2-ministral-vision-20261223.json)

候选 `291552.0` 在单张 RTX 4090 上通过原断言，后端回退为零。语言模型的 8,704 次注意力调用均使用 FlashAttention。Swift 和 Jinja 两套模板的 128 步分数完全相同。与原生 `281257.0` 相比，每套模板前 56 步的 7,340,032 个同上下文分数中仍有 940,055 个超差，最大绝对误差为 0.15625。第 56 步候选对词元 29025 和 3435 均给出 15.6875，选择了 3435。原生对 29025 给出 15.75 并选择该词元。L2 未通过。 [JSON](b-astra2-ministral-flash-20261223.json)

候选 `291835.0` 拆开 YaRN 的两次乘法并使用 FlashAttention。与原生 `281257.0` 对比，Swift 和 Jinja 各自前 8 步分数逐值一致，第 9 步开始超差。每套模板前 56 步各有 547,935 个分数超差，最大绝对误差 0.21875。第 56 步原生选择 29025，候选选择 3435。 原断言通过，后端回退为零，L2 未通过。 [JSON](b-astra2-ministral-decode-20261223.json)

候选 `292547.0` 全词表分数逐值一致，已通过[限定配置 CUDA L2](b-astra2-ministral-reasoning-l2-20261223.md)。
