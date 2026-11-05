# CUDA-16 public NeFTune replay

This task-local replay reproduces the accepted three-step public Swift SFT integration check. It does not change the shared adapter pin or claim support beyond this fixture.

## Frozen inputs

- Executed downstream checkout: commit `ec960052ce9321bb43b81275e1c504439acca0ab`. The subsequent `03a684b` commit records the run.
- Test: `tests/test_public_neftune_cuda.py`; acceptance helper: `examples/train/tuners/neftune/neftune_acceptance.py`.
- Public Swift: `modelscope/ms-swift` commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` (4.5.2).
- Core and compatibility source: commit `77236a54b5c2a6241c947a9833ac63f22cffa53e`.
- Fixture: `train.jsonl` (three rows), SHA-256 recorded in `SHA256SUMS`.
- Training seed and data seed: 2026; batch size 1; three optimizer steps; LoRA rank 8, alpha 32, dropout 0; FP32; NeFTune alpha 5; one CUDA GPU. The test validates each shuffled question against its paired answer in labels rather than assuming fixed row order.
- Model: cached `Qwen/Qwen2-0.5B`; verify the model/config/tokenizer hashes in the archived `model-receipt.json` before reuse.

## Replay

Use the exact checkout and its committed test, copy `train.jsonl` to a local path, and set `CUDA16_RUN_NEFTUNE_CUDA=1`, `CUDA16_MODEL`, `CUDA16_DATASET`, and a fresh `CUDA16_OUTPUT`. Install/use the pinned candidate environment and core/compat sources from the training protocol. Run only on one CUDA GPU:

```sh
PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MODELSCOPE_OFFLINE=1 \
  CUDA16_RUN_NEFTUNE_CUDA=1 CUDA16_MODEL=/path/to/Qwen2-0.5B \
  CUDA16_DATASET=/path/to/train.jsonl CUDA16_OUTPUT=/path/to/new-output \
  python -m pytest -q -p no:cacheprovider tests/test_public_neftune_cuda.py
```

The original Slurm submission file is preserved as `run-public-neftune-pytest.sbatch`; it binds the tested server paths and is provided for provenance. The assertions require three finite losses and gradients, a nonzero gradient and changed trainable parameters at every step, fixture question/answer pairing, exact source identities, and fallback count zero.

## Accepted evidence

Job 157285 passed `1 passed in 43.79s` on one RTX 4090. Its original measurement and logs are archived with the CUDA-16 task evidence. The earlier job 157278 failed only because the test assumed fixed row order; its original logs and measurements remain preserved. No replay job is launched by packaging this bundle.
