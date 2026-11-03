# Official guides and capability scope

[中文](upstream-guide.md) · [README](../README.en.md)

Use [pinned official Swift sources](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) and tutorials directly; this repository adds environment, version and evidence rules:

- [Pretraining and fine-tuning](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Pre-training-and-Fine-tuning.md)
- [RLHF](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/RLHF.md) and [GRPO](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/GetStarted/GRPO.md)
- [Tuner usage](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Use-tuners.md)
- [Inference and deployment](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Inference-and-deployment.md)
- [Megatron](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Quick-start.md)

`support/upstream-catalog.json` statically enumerates model-family, Swift-native tuner, standard/Megatron Trainer, CLI, task and RLHF axes. Each axis is maintained separately. Unknown registry constructions fail closed and require extractor review.

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
python tools/support_matrix.py --update
```

The unchanged complete `tests/` directory is licensed and hash-locked. Complete `swift/` source lives under isolated static `upstream/snapshot/source/` for registry and installed-file validation, never as the runner's import target. Default suites select only a subset. Training, models, services and distributed tests have additional prerequisites. Official tests execute in an external temporary copy to preserve the immutable snapshot.


Official [example directories](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples) are listed by task in the [support table](support.en.md), alongside unit tests. Follow the linked upstream directory and select a script, model and dtype for your hardware; record the chosen configuration in the [validation record](validation.en.md).

## Command reference

- [Megatron Export](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/export.py)
- [Megatron Pretraining](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/pt.py)
- [Megatron Preference and reinforcement learning](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/rlhf.py)
- [Megatron Supervised fine-tuning](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/_megatron/sft.py)
- [Application interaction](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/app.py)
- [Deployment](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/deploy.py)
- [Evaluation](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/eval.py)
- [Export](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/export.py)
- [Inference](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/infer.py)
- [LoRA merging](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/merge_lora.py)
- [Pretraining](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/pt.py)
- [Preference and reinforcement learning](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rlhf.py)
- [Rollout service](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/rollout.py)
- [Sample generation](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sample.py)
- [Supervised fine-tuning](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/sft.py)
- [Web interface](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/swift/cli/web_ui.py)
