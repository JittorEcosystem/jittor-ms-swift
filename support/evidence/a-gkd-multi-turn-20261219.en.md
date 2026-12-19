# test_multi_turn · CUDA L1

`tests/train/test_gkd.py::test_multi_turn` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `79ba2882b0d60acb68b17ee07c13340a0c9c8de8b992837ec47d97c0929a601f`

Both runs used Qwen2.5-0.5B as the student, Qwen2.5-1.5B-Instruct as the teacher and the original English Alpaca dataset. The limit of two turns, 256 completion tokens, two generations, batch size two and one accumulation step were unchanged. The candidate used the native asset verifier and trained for all 99 steps.

The candidate saved checkpoints at steps 50 and 99. GPU-free archive Steps 277249.4 and 277249.5 each verified 336 finite tensors, including 168 nonzero LoRA B tensors. Steps 277249.1 through .3 only inspected compilation. Training and inference used CUDA. The original default merged LoRA on CPU. Final evaluation loss was 0.06409489. Candidate warnings concerned the TRL API migration and the data loader using one prefetch thread in place of a worker process.

checkpoint-99 SHA-256 `613310466f410cc1bc10a939c887674c16236ac71dd7161b6766b6a4ae026999` · JSONL SHA-256 `c83b713417607fe93c3413a4c9eaa4b7e9df5a40f8c8f16e1b900910e8cfa3d4`

`AI-ModelScope/alpaca-gpt4-data-en#200` · `math_tip_trick` · LoRA

| Framework | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 248405.0 | cscg-qh17 · 1 × RTX 4090 | 1195.558 | `5109617d097ee45484dae5d4d3efbf55c394a5d142fe423e635c6e4638803651` |
| Jittor 2.0.2 | 277249.0 | cscg-qh06 · 1 × RTX 4090 | 8478.362 | `4f7bc48f5449e1a98fe063ed08ee9bd11ea57e24f4bab19de43062c2d16609f9` |

The original test passed once on each backend with no errors, skips or expected failures. All 532 upstream file digests were unchanged during candidate execution, with zero backend fallbacks. Acceptance covers functionality only. Stepwise numerical parity, resume and performance remain unverified.

[Jittor 0fd619188](https://github.com/King-Wood-Shen/jittor/commit/0fd619188d0beb30150695b7826ea88a9d10ecbf) · official.json SHA-256 `ddd9dd6e155ad26cc8df41f1f9e04df74f29d05def310039712321a39cfd72f0`

## Archived adapter comparison

This read-only comparison used CUDA runs 248405.0 and 277249.0. Both archives matched their file hashes. At each checkpoint all 336 tensor names, shapes, dtypes and zero masks matched. Values were finite. Every tensor differed in at least one position.

Relative error divides the norm of the difference by the native Euclidean norm. The final column applies the same calculation to the net parameter change since the previous row. This does not compare individual optimizer steps. Matching initial parameters and training inputs remain unverified. Training L2 remains open.

| Step | Relative error | Maximum absolute difference | Relative change error |
|---:|---:|---:|---:|
| 50 | 0.068601 | 0.00388712 | – |
| 99 | 0.071106 | 0.00412258 | 1.025505 |

Native and candidate adapter SHA-256

- 50 · `22875e0f022550a31ac92b9b46f71a95c72eca584f4b720786fb743011f869c7` · `451634f8fa9c1d55a430f23da445e091c160f5e11ed16c3d8b3a3a6c1b9c7a94`
- 99 · `48aee052ff9dcc0ba05a9e4280870c23945547cdebec298eb9a3dcb08e0c4c62` · `613310466f410cc1bc10a939c887674c16236ac71dd7161b6766b6a4ae026999`
