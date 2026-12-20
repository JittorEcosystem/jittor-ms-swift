# Qwen2.5-VL-3B 图像问答 · 限定配置 CUDA L1

`tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `7e8d2c1a71517655fa20ac8642a62a8d86c65ec68c116f434957a02438149255`

`Qwen/Qwen2.5-VL-3B-Instruct` · ModelScope `1b5a7674d40a0ac9acef541a46fed12d710bd36b` · `cat.png` SHA-256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.5.1+cu124 · `275959.0` | qh04 · 1 × RTX 4090 | 20.668 | `3b262b4c62b657d69935860ffb3b4689b3d9c17df537884b002a3c4cd4b4e1c1` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/1c765d63aebb24db79947283b78e54d9abbabbcd) · `276120.0` | qh04 · 1 × RTX 4090 | 530.944 | `0d0be531a2cfb0ad8505d2a2db33b0bf7a023d357aed808927f8a13eda466d81` |

每端各通过 1 项，无失败、错误或跳过。原版用例先执行 Swift 再执行 LMDeploy pipeline，保留原图、提示词、64 个生成 token 上限及回复逐字相等断言。pytest 设置阶段提供脚本入口导入的三个 Swift 名称。两端按摘要校验 15 个模型文件，使用 LMDeploy 0.7.3 的 PyTorch 引擎、eager 模式和 Transformers 4.56.2。后者超出引擎提示的版本范围，两端退出时各有 4 条异步任务清理警告。

候选 `275963.0` 在 unique_consecutive 拼接窗口边界时混用 CPU 和 CUDA。`276051.0` 在同卡复现旧错误，个人分支 `1c765d63a` 使临时张量跟随输入设备，索引回归通过。两路回复仍在前 60 个相同字符之后分叉。原生沿用默认模板选择。最终候选仅对该模型将 LMDeploy 自动匹配的 qwen2d5 改为已有 qwen 模板，去除额外身份说明，渲染结果与模型自带模板逐字相等。

候选使用 Jittor 的 Torch 接口与 Triton 3.1 CUDA 桥接，eager 模式不申请图池，并传递异步生成异常。两次视觉前向的 Jittor BF16 输入 [2916,1176] 和输出 [729,2048] 均位于 cuda:0。共记录 130 次模型前向返回。532 份源码摘要不变，运行前后和视觉观察点均为零回退。原生与候选采样显存峰值为 22170 和 21708 MiB。

只验证各环境内部的两路回复相等。跨框架数值、质量、性能和默认配置未验收。执行凭证 SHA-256 `88f87e1b23704fd6c2373942784a03ec3d837a577db7406b43656ab78831fa38`，视觉记录 SHA-256 `77acc266a3b13d703a36fc58b13edc37afa08c7cb2d7a3cea16a4ff73cc0228d`。

## 视觉分段对照

原生 `283107.0` 与候选 `283111.0` 在首块后半段的 7 个检查点一致。`283298.0` 以该原生首块输出和已核验的旋转位置编码为输入，在单张 RTX 4090 上用 Jittor 重放第 2 至 32 块与合并层。RMSNorm 的 Triton 3.1 编译使用实测的 16 字节指针对齐信息。第 8、16、24、32 块使用全序列注意力，其余重放块各用 49 个窗口。

[特征对照](g-astra2-qwen-vision-20261221.json)中，BF16 输出转成 FP32 后的 1,492,992 个值与原生 `282539.0` 逐字节相同，后端回退为零。此前 `283198` 在空间检查时退出，没有计算 Step。该分段诊断未验证连续端到端推理或语言模型分数，保留 L1。

## 语言模型首层

原生 283538.0 和候选 283551.0 各用一张 RTX 4090，重建 754 个输入位置，其中 729 个使用图像特征。两端输入及参数哈希一致。独立探针检查输入、权重、输出指针均满足 16 字节对齐后，向 Triton 3.1 编译器传入对齐属性。两次候选回放的 RMSNorm 与 QKV 均和原生逐位一致。[数组哈希和差异](g-astra2-qwen-language-20261221.json) 仅覆盖首层，尚未验证带此属性的完整推理。
