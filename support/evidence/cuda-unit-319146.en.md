# Qwen2 loading with managed CUDA memory

`tests/general/test_model.py::test_qwen2` · Swift `ff512877` · Qwen/Qwen2-7B-Instruct `f2826a00ceef68f0f2b946d945ecc0477ce4450c`

| Backend | Slurm Step | GPU | pytest (s) | get_model_processor #3 (s) | GPU peak (MiB) |
|---|---|---|---:|---:|---:|
| PyTorch 2.11.0+cu130 | 319146.0 | qh04 · 1 × RTX 4090 | 147.135 | 11.874 | 24080 |
| Jittor 2.0.2 | 319117.0 | qh04 · 1 × RTX 4090 | 673.638 | 29.940 | 24080 |

Both independent processes passed the original pytest node with exit code 0. Native attempt 319111.0 failed because the global allocator lacked device statistics. Step 319146.0 used a local managed PyTorch pool for loading. Jittor used its CUDA managed allocator and reported zero fallbacks after the parameter checks. All weights and original call arguments were retained. Managed pages can migrate. Simultaneous GPU residency of all weights was not verified.

- L1 passed. The offline ModelScope and Hugging Face tokenizer calls returned no model. The third call loaded FP32 weights on cuda:0 with flash_attn and selected flash_attention_2. Slurm cgroups, a single visible GPU UUID and the process device count confirmed isolation.
- L2 passed. All three tokenizer probes returned the same five IDs. Each of the 339 contiguous CUDA FP32 parameters matched its source name and shape and exposed a managed pointer. All 7,615,616,512 BF16 elements across four source shards were finite. The reference placed each BF16 value in the high half of an FP32 word with zero low bits. After synchronization, both loaders matched the same per-tensor SHA-256 manifest across 30,462,466,048 bytes.
- The test has no forward pass, attention computation, training or recovery. L3 and L4 do not apply. The third call excludes subsequent synchronization and verification. Pytest time includes verification. GPU peaks use device samples approximately 100 ms apart. Page migration, reading and hashing were not timed separately. These timings do not measure inference speed.

| SHA-256 | Digest |
|---|---|
| tests/general/test_model.py | `8d3554febad9553322f491b7d8243c6cb5773811bbb61f3d8b65a9b5eaf6a8b7` |
| FP32 manifest | `ad91bad43889a8716dd2fb23ad998be614ebb1027d1ff4811a349a403ee4a5ee` |
| 319146.0 JUnit | `efebd9df8650f91e8dce1640baf4403089d5805d1600b437683d49780966e95c` |
| 319146.0 receipt | `da51f94579c3b781a3c1d2a60863e55021dbc5bbedecd0caf675513ee8b2ed26` |
| 319117.0 JUnit | `ecda01d74fdd4eba9baf0ce0ad4ef6f24b4d9a4f925db4ce3532cb82d6848d6c` |
| 319117.0 receipt | `83b0e8d4edbb9efd10a5ce3d43f747fd3b6d33fe48b0f6ccd82ef904885a907c` |
