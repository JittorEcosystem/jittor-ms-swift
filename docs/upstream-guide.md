# 官方教程与能力范围

[English](upstream-guide.en.md) · [README](../README.md)

直接使用[固定 Swift 源码](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)的官方教程，只在本仓补环境、版本和证据规则：

- [预训练与微调](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Pre-training-and-Fine-tuning.md)
- [RLHF](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/RLHF.md) 与 [GRPO](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/GRPO/GetStarted/GRPO.md)
- [tuner 使用](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Use-tuners.md)
- [推理与部署](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Instruction/Inference-and-deployment.md)
- [Megatron](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source/Megatron-SWIFT/Quick-start.md)

`support/upstream-catalog.json` 从原始源码静态枚举 model family、Swift-native tuner、标准/Megatron Trainer、CLI、task 和 RLHF 轴。各轴分母独立，不相加成一个支持率；登记不代表依赖已装或数值可用。官方扩展教程和实验入口同样不代表当前支持。新版未知注册结构会拒绝解析，要求显式更新提取器。

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
python tools/support_matrix.py --update
```

完整原始 `tests/` 随许可证与逐文件 SHA256 保存。完整 `swift/` 放在隔离的静态 `upstream/snapshot/source/`，用于注册表和实际安装文件验证，运行器不会导入该副本。默认套件仅为精选文件；全量训练、模型下载、服务和分布式测试有额外前置条件。官方测试写入临时外部目录，避免污染固定快照。

支持页将单测汇总为一行，与可执行的公开 CLI 入口并列；底层记录保留每个测试模块，并核对固定 CLI 映射声明。注册表、配置和文档目录只保留作维护数据，不作为支持条目。
