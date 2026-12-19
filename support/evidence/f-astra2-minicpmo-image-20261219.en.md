# MiniCPM-o 2.6 image comparison · repaired CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmo` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

`OpenBMB/MiniCPM-o-2_6` · `e6da914adef31de63b70309b86d851c222640efa` · [SHA-256](f-astra2-minicpmo-image-20261219.json)

| Step | CUDA | Transformers | JUnit (s) |
|---|---|---|---|
| PyTorch 2.13.0+cu130 · `276250.0` | qh09 · 1 × RTX 4090 | 4.51.3 | 19.286 |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/0d9593ee2188d021a620f670c1cb64e3bd131bc9) · `278470.0` | qh07 · 1 × RTX 4090 | 4.51.3 | 494.680 |

Each Step passed one test with zero errors, failures or skips. Both verified 41 files at the same model revision and read cat.png and animal.png twice in upstream order. The original prompt, generation settings and literal assertion were preserved. All four calls matched on 722 input IDs, 67 generated IDs and the full response. The two runs used separate physical GPUs. Intermediate tensors were only partially checked, so this record counts scoped L1 only.

The candidate used BF16, cuBLAS 12.4.5.8 and cuDNN 9.19.0.56 with automatic and asynchronous flushing disabled. Slurm exposed one GPU. Sampled memory peaked at 18,658 MiB. The backend recorded zero fallbacks and 3,752 FlashAttention hits. Both extension digests matched before and after execution.

Step `278342.0` diverged at generated token 49. With fixed native visual features, `278386.0` matched through token 49. After changing cuDNN, all four layouts reproduced the native convolution digest in `278420.0`. Step `278439.0` timed out during cold compilation. Step `278456.0` completed the build and verified the attention output. This result covers the two-image case under the specified repaired configuration.
