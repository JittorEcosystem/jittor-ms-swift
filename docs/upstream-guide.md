# 官方教程与能力范围

[English](upstream-guide.en.md) · [README](../README.md)

直接使用[固定 Swift 源码](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)的官方教程，只在本仓补环境、版本和证据规则：

- [预训练与微调](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Pre-training-and-Fine-tuning.md)
- [RLHF](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/RLHF.md) 与 [GRPO](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/GetStarted/GRPO.md)
- [tuner 使用](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Use-tuners.md)
- [推理与部署](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Inference-and-deployment.md)
- [Megatron](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Quick-start.md)

`support/upstream-catalog.json` 从原始源码静态枚举 model family、Swift-native tuner、标准/Megatron Trainer、CLI、task 和 RLHF 轴。各轴分母独立，分别维护。新版未知注册结构会拒绝解析，要求显式更新提取器。

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
python tools/support_matrix.py --update
```

完整原始 `tests/` 随许可证与逐文件 SHA256 保存。完整 `swift/` 放在隔离的静态 `upstream/snapshot/source/`，用于注册表和实际安装文件验证，运行器不会导入该副本。默认套件仅为精选文件；全量训练、模型下载、服务和分布式测试有额外前置条件。官方测试写入临时外部目录，避免污染固定快照。


官方 [examples 目录](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples)按任务列入[支持表](support.md)，与单测并列。沿用对应上游目录的教程，选择适合硬件的脚本、模型与精度，将选定配置写入[验证记录](validation.md)。

## 命令参考

- [Megatron 模型导出](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py)
- [Megatron 预训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py)
- [Megatron 偏好与强化学习训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py)
- [Megatron 监督微调](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py)
- [应用交互](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py)
- [模型部署](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py)
- [模型评估](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py)
- [模型导出](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py)
- [模型推理](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py)
- [LoRA 合并](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py)
- [预训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py)
- [偏好与强化学习训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py)
- [采样服务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py)
- [样本生成](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py)
- [监督微调](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py)
- [网页交互界面](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py)
