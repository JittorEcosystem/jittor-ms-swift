# Qwen2-VL-7B-Instruct · LoRA · CUDA L1

[`tests/train/test_freeze.py::test_lora_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Jittor 2.0.2 · Transformers 5.13.0 · Qwen/Qwen2-VL-7B-Instruct `ddf2be4`

单卡功能对照。原生 PyTorch 记录为 299815.0。Jittor 314575.0 在 cscg-qh04 使用一张 RTX 4090，作业与 Step 均正常退出。原例请求设备 0,1，设备保护保留分配的设备 0。未验证双卡执行、数值对齐或性能。

官方测试和断言未修改。使用原版本的本地模型、COCO 与 Alpaca 数据和逐张校验的图片。Jittor 兼容入口通过 tensorboardX 写入训练日志，并将已有梯度裁剪函数导出到 Accelerate 使用的公开名称。训练时全部参数位于 cuda:0，冻结语言和视觉主干，只有对齐层的 151,552 个参数可训练。38 条训练和 2 条验证，完成 5 步并保存检查点。后端回退计数前后均为 0。JUnit 通过 1 项，耗时 680.445 秒，无错误、失败或跳过。

[训练日志复核](align-first-sample.json)显示，两端使用 Transformers 5.13.0，打印样本的 156 个输入 ID 和标签一致。日志不足以确认整批相同。原生与 Jittor 的首步损失分别为 2.416 和 7.394，词元准确率分别为 50.68% 和 4.063%，训练汇总损失分别为 1.297 和 7.619。数值对齐尚未通过。

[两个旋转位置编码模块的 CPU 对照](align-meta-317239.json)使用训练日志所列的 Jittor 源码版本。在 meta 上下文中，Transformers 用于识别设备的空张量报告 CPU，两个模块在 `post_init()` 时就被标记为已初始化。原生 PyTorch 此时推迟初始化。训练日志未记录这些标记，尚不能据此判定五步损失差异的成因。

SHA-256

- raw.log `e6dd3f8fe0346e116a6c4233534230c3df4bb07ade78383f8342ad2155e6f897`
- receipt.json `745ce8a6ad73cfd930e9e89f3de72b683cb21ca83b7c334849dd0123867b8fa8`
- junit.xml `9417b7dd0887d68c2f533384339116027be40fc5a171d5c4385b24867c5a3e30`
- device `d36dc366c554d1dd9fb904f0638ffad4a792d2c9581bfa1b7dbae1b8b068a0e2`
- sacct `3cc21fe10717402fc02d494048f69d22d2ab32b489f2c05eb98d7fa5b6eaa3c6`
- step `c8dc451d8445a19d2431ae789024f938d263264a130b343c18a24656a344c30f`
- test_freeze.py `5b765906cd054fdfdb43b3963148a95c90896ad90cc8186bbccdc8d389fc4b36`
- launcher manifest `4e07a01b8faa7c99e5cbf967009ad62b0f25a10e412c99e5d5f236fac6f2b77f`
- trainer_state.json `b2a973418236363f78750a3a7dd53a06237865393e62c6728f8ed25880b21d70`
- args.json `b912cf2d80e2c7f4bfe3652d574a58526a2d8c30f422bda13588b600b086cb1f`
- adapter_config.json `ab70234a4410fc1b20151a84da1ab04ea490ad678f70d8094261d21984ea9f28`
- adapter_model.safetensors `31a6f65bfaabdd86c2a3eb12c54597f92596d00fdaeff9331578b1e127e99536`
