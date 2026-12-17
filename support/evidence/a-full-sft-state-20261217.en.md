# Full SFT update and checkpoint · CUDA L3

[tests/train/test_sft.py::test_full_sft_minimal](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

The L1 results from native `190689.86` and Jittor `190689.87` are reused. Slurm `274341.0` collected the missing state evidence on one RTX 4090 with a verified CUDA UUID. Jittor `aa853acb2b2da8995dae10edcd6cf6195bd5ab5d` passed the original assertion in the unchanged file, 1/1 in 547.81 seconds under pytest. DataLoader warned that the compatibility layer used one prefetch thread.

- `Qwen/Qwen2-0.5B` revision `64c24a46f4b9bed1f6b918e328cd1e4554784ce7`, `AI-ModelScope/alpaca-gpt4-data-zh#20`. Batch size and gradient accumulation were both 1. Input IDs, labels and mask each had shape `[1, 362]` on `cuda:0`.
- All 494,032,768 BF16 parameter elements were trainable. Loss was 1.8702369928359985. All 290 parameter tensors had gradients. One AdamW update at 1e-5 changed 242 tensors. All 988,065,536 moment elements resided on CUDA. Fallback count stayed at zero.
- Hashes matched the archive for all 16 files in `checkpoint-1`. All 290 saved tensors matched the live model. The output head shared its weight with the token embedding. Optimizer, scheduler and RNG state survived lossless readback. The raw archive contains 4,956,611,613 bytes.
- L3 covers the original single step and save. Resume, paired numerical agreement and performance remain unverified. No new L1, L2, L4 or full acceptance.

| SHA-256 | |
|---|---|
| `test_sft.py` | `ec4842aba0f418e9329802be7f67d0ad77c49f7223d0010fd2c93ec15306ddf3` |
| `observer` | `99fec69a34173a50b5cc27e935bc60bd830a8fef16fdec91411be23590968c40` |
| `state-acceptance.json` | `49ed866b9b91f8fdac6b7210e36a965ed52127ea92bea55ff9e44255cfb531f5` |
| `raw-preservation.json` | `1ece1881fd7e6386bdcb447ffdfdeff7b5ed536d355e7ec076882f536880a5c9` |
| `junit.xml` | `174bb81e2c09b415e04fe584d4185c0869d127f1785c600a88920032130cc101` |
| `model.safetensors` | `1c6792273f05886ab02320e28601b7d0d28b80df9e393925f3213563a1e236c3` |
| `optimizer.pt` | `9616e9dae44a3ec27863d9ee8e3bf11b1cf7be8c9e42e210226e89d8645189c6` |
| `rng_state.pth` | `f238e01684cd1060c0c9d055e20076853f0b2c52891b029b9a0e17b9e734db19` |
| `scheduler.pt` | `2a520226185d4511a241bacffdf24ee10cf3482f8e03ac8ac377d068ba8569e7` |
