# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

每项任务选择可运行的代表配置验收，不要求所有脚本通过；未选配置保持未验证。“部分”指覆盖范围有限，不表示代表配置失败。

[验证记录](validation.md) · [测试与验收规则](testing.md)

| 任务 | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [单测](testing.md) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) | [未验证](validation.md#unit-tests) |
| [Megatron 模型导出](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py) | [未验证](validation.md#swift-cli-megatron-export-py) | [未验证](validation.md#swift-cli-megatron-export-py) | [未验证](validation.md#swift-cli-megatron-export-py) | [未验证](validation.md#swift-cli-megatron-export-py) |
| [Megatron 预训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py) | [未验证](validation.md#swift-cli-megatron-pt-py) | [未验证](validation.md#swift-cli-megatron-pt-py) | [未验证](validation.md#swift-cli-megatron-pt-py) | [未验证](validation.md#swift-cli-megatron-pt-py) |
| [Megatron 偏好与强化学习训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py) | [未验证](validation.md#swift-cli-megatron-rlhf-py) | [未验证](validation.md#swift-cli-megatron-rlhf-py) | [未验证](validation.md#swift-cli-megatron-rlhf-py) | [未验证](validation.md#swift-cli-megatron-rlhf-py) |
| [Megatron 监督微调](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py) | [未验证](validation.md#swift-cli-megatron-sft-py) | [未验证](validation.md#swift-cli-megatron-sft-py) | [未验证](validation.md#swift-cli-megatron-sft-py) | [未验证](validation.md#swift-cli-megatron-sft-py) |
| [应用交互](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py) | [未验证](validation.md#swift-cli-app-py) | [未验证](validation.md#swift-cli-app-py) | [未验证](validation.md#swift-cli-app-py) | [未验证](validation.md#swift-cli-app-py) |
| [模型部署](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py) | [未验证](validation.md#swift-cli-deploy-py) | [未验证](validation.md#swift-cli-deploy-py) | [未验证](validation.md#swift-cli-deploy-py) | [未验证](validation.md#swift-cli-deploy-py) |
| [模型评估](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py) | [未验证](validation.md#swift-cli-eval-py) | [未验证](validation.md#swift-cli-eval-py) | [未验证](validation.md#swift-cli-eval-py) | [未验证](validation.md#swift-cli-eval-py) |
| [模型导出](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py) | [未验证](validation.md#swift-cli-export-py) | [未验证](validation.md#swift-cli-export-py) | [未验证](validation.md#swift-cli-export-py) | [未验证](validation.md#swift-cli-export-py) |
| [模型推理](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py) | [未验证](validation.md#swift-cli-infer-py) | [未验证](validation.md#swift-cli-infer-py) | [未验证](validation.md#swift-cli-infer-py) | [未验证](validation.md#swift-cli-infer-py) |
| [LoRA 合并](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py) | [未验证](validation.md#swift-cli-merge-lora-py) | [未验证](validation.md#swift-cli-merge-lora-py) | [未验证](validation.md#swift-cli-merge-lora-py) | [未验证](validation.md#swift-cli-merge-lora-py) |
| [预训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py) | [未验证](validation.md#swift-cli-pt-py) | [未验证](validation.md#swift-cli-pt-py) | [未验证](validation.md#swift-cli-pt-py) | [未验证](validation.md#swift-cli-pt-py) |
| [偏好与强化学习训练](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py) | [未验证](validation.md#swift-cli-rlhf-py) | [未验证](validation.md#swift-cli-rlhf-py) | [未验证](validation.md#swift-cli-rlhf-py) | [未验证](validation.md#swift-cli-rlhf-py) |
| [采样服务](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py) | [未验证](validation.md#swift-cli-rollout-py) | [未验证](validation.md#swift-cli-rollout-py) | [未验证](validation.md#swift-cli-rollout-py) | [未验证](validation.md#swift-cli-rollout-py) |
| [样本生成](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py) | [未验证](validation.md#swift-cli-sample-py) | [未验证](validation.md#swift-cli-sample-py) | [未验证](validation.md#swift-cli-sample-py) | [未验证](validation.md#swift-cli-sample-py) |
| [监督微调](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py) | [未验证](validation.md#swift-cli-sft-py) | [未验证](validation.md#swift-cli-sft-py) | [未验证](validation.md#swift-cli-sft-py) | [未验证](validation.md#swift-cli-sft-py) |
| [网页交互界面](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py) | [未验证](validation.md#swift-cli-web-ui-py) | [未验证](validation.md#swift-cli-web-ui-py) | [未验证](validation.md#swift-cli-web-ui-py) | [未验证](validation.md#swift-cli-web-ui-py) |
