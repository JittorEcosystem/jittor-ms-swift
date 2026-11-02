# Official guides and capability scope

[中文](upstream-guide.md) · [README](../README.en.md)

Use [pinned official Swift sources](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) and tutorials directly; this repository adds environment, version and evidence rules:

- [Pretraining and fine-tuning](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Pre-training-and-Fine-tuning.md)
- [RLHF](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/RLHF.md) and [GRPO](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/GRPO/GetStarted/GRPO.md)
- [Tuner usage](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Use-tuners.md)
- [Inference and deployment](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Instruction/Inference-and-deployment.md)
- [Megatron](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/docs/source_en/Megatron-SWIFT/Quick-start.md)

`support/upstream-catalog.json` statically enumerates model-family, Swift-native tuner, standard/Megatron Trainer, CLI, task and RLHF axes. Denominators remain separate; registrations are not installed dependencies or numerical acceptance. Optional guides and experimental entry points are also pending. Unknown registry constructions fail closed and require extractor review.

```bash
python tools/upstream_inventory.py
python tools/upstream_inventory.py --write-catalog
python tools/support_matrix.py --update
```

The unchanged complete `tests/` directory is licensed and hash-locked. Complete `swift/` source lives under isolated static `upstream/snapshot/source/` for registry and installed-file validation, never as the runner's import target. Default suites select only a subset. Training, models, services and distributed tests have additional prerequisites. Official tests execute in an external temporary copy to preserve the immutable snapshot.

The support page combines one unit-test summary with executable public CLI entries; underlying records retain each test module, with entry declarations checked against the fixed CLI mapping. Registry/config/document inventories remain maintenance data, not support rows.
