# Qwen2-VL-7B-Instruct · Full · CUDA L1

[`tests/train/test_freeze.py::test_full_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Jittor 2.0.2 · Transformers 5.13.0 · Qwen/Qwen2-VL-7B-Instruct `ddf2be4`

单卡功能对照。原生 PyTorch 记录为 314071.0。Jittor 314548.0 在 cscg-qh04 使用一张 RTX 4090，作业与 Step 均正常退出。原例请求设备 0,1，设备保护保留分配的设备 0。未验证双卡执行、数值对齐或性能。

官方测试和断言未修改。使用原版本的本地模型、COCO 与 Alpaca 数据和逐张校验的图片。Jittor 兼容入口通过 tensorboardX 写入训练日志，并将已有梯度裁剪函数导出到 Accelerate 使用的公开名称。训练时全部参数位于 cuda:0，冻结语言和视觉主干，只有对齐层的 44,575,744 个参数可训练。38 条训练和 2 条验证，完成 5 步并保存检查点。后端回退计数前后均为 0。JUnit 通过 1 项，耗时 806.666 秒，无错误、失败或跳过。

[训练日志复核](align-first-sample.json)显示，两端使用 Transformers 5.13.0，打印样本的 156 个输入 ID 和标签一致。日志不足以确认整批相同。原生与 Jittor 的首步损失分别为 2.416 和 7.392，词元准确率分别为 50.68% 和 4.063%，训练汇总损失分别为 1.297 和 7.611。数值对齐尚未通过。

[两个旋转位置编码模块的 CPU 对照](align-meta-317239.json)使用训练日志所列的 Jittor 源码版本。在 meta 上下文中，Transformers 用于识别设备的空张量报告 CPU，两个模块在 `post_init()` 时就被标记为已初始化。原生 PyTorch 此时推迟初始化。训练日志未记录这些标记，尚不能据此判定五步损失差异的成因。

SHA-256

- raw.log `8cce8527f43d532a2f88b6bb968ae26160ecb1b3f02ad5d9952e2f44cb9166c7`
- receipt.json `7437386894fa16a713fdfb51b614964c9ca25ee4201f0088c61488f6665c8ecd`
- junit.xml `6c7eba5feb09720a4f969eafced73a4da5e97589922ef1421302f14bdf3213aa`
- device `f1d663b973b1ac8722deaea83b5906428ee3ea90323ce67d22dcc547b1f59ccb`
- sacct `bdf368ac92d0023b017f495a275c342bd895db6fc2ffae60e82788804cfa1c5b`
- step `b7ddeea3d9bb907348ab0aae69ec29e9f6ccefda094b37f973d85b74661c0087`
- test_freeze.py `5b765906cd054fdfdb43b3963148a95c90896ad90cc8186bbccdc8d389fc4b36`
- launcher manifest `233bb94a58f00cda19141be5f0d9a712175d5ce9bed729ebcfcc59eb72bc8bbe`
- model-00001-of-00004.safetensors `57c566fc889d84bdcf417ef4c55e9c40838008c91b557359305962d7327097c8`
- model-00002-of-00004.safetensors `f278e86aacba76e805e1166d99ddcc0ac47e1ca83d3e157e1b009bade61ca235`
- model-00003-of-00004.safetensors `50d60789ca411774c169cf35960d605ea9a134cc1982cf4a89ffa3ed55d901fb`
- model-00004-of-00004.safetensors `c7011994019686eb3d9401a8999babddab0dadb83e26e1392e35a788e49e1847`
- trainer_state.json `7a4e56439c120871ecf0c9e91a0225f673635951387028700df1802875e805ee`
- optimizer.pt `c04e8b5f17d3c63361812e4950f2643735b2c1628b5b6eb12ce394f8c8e41a30`
- scheduler.pt `c8cbe1029ce58a9aa5bbe8ef1efcb936afcb4894e7eb9e4a4fb9d3eb38c64123`

## 采样顺序和旋转频率对照

恢复 148 个旋转频率值并对齐采样顺序后，[326492.0](full-aligner-326492.json) 在 qh04 单卡完成两次更新后发生段错误。记录显示预取和前向同时执行，尚不能确定原因。[326575.0](align-326575.0.json) 在 qh11 使用一张 RTX 4090 串行加载数据，19 个微批次与原生 314071.0 顺序相同，完成五步，pytest 通过，回退为零。原生与候选的首步损失分别为 2.416 和 2.421，评估损失为 1.495 和 1.502。频率经过人工恢复，尚缺完整梯度与优化器轨迹对照。

[326894.0](align-326894.0.json) 在 qh04 使用一张 RTX 4090 串行加载数据，未人工替换旋转频率。五步 pytest 通过，回退为零，19 个微批次顺序与 314071.0 一致。原生与候选的训练损失分别为 1.297 和 1.298，评估损失分别为 1.495 和 1.508，首次梯度范数分别为 1.516 和 1.481。完整梯度和优化器状态仍待核验。

[五步配对轨迹](align-trace-327102.json)由 327102.0 和 327102.1 在 qh04 同一张 RTX 4090 上先后采集。两端 pytest 均通过，候选串行加载，回退为零。6 个可训练张量的初值及 19 个训练批、2 个评测批的输入一致。视觉旋转频率相同。两个语言旋转频率缓冲区的摘要与[已逐值核对的数组](a-operator-localization-20261212.json)相同，每个缓冲区的 64 个 FP32 值中仅 1 个不同，绝对差约 2.91 × 10⁻¹¹。

误差限为 0.01 + 0.01 × 原生绝对值。846,939,136 个梯度值及参数、AdamW 一阶矩、二阶矩各 222,878,720 个值均在容差内。梯度有 443,936 处零与非零不一致，两个矩各有 53,371 处。21 个损失中首个评测批超差，绝对差约 0.016005。保留功能通过，数值验收仍未通过。

[纯文本评测批复核](align-text-327302.json)仅重放首个评测批，未更新参数。327302.0 和 327302.1 在 qh04 同一张 RTX 4090 上顺序运行。两端输入与上次对应批一致。Swift 对纯文本另建一张黑色占位图，视觉合并模块执行一次，其输出均值乘零后加到文本嵌入。两端该项均为零，语言模型入口张量相同。

首个语言块的输出最大绝对差为 0.03125，均在原容差内。第二个语言块出现 2 个超差值。原生损失为 0.590715，候选为 0.606720，绝对差与五步训练后的超差值完全相同。候选回退为零。此差异在更新前已能复现，后续核查从语言模型前两层开始。
