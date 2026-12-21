# MiniCPM-V 4.5 · Configured CUDA L2

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

ModelScope `fdf79bdaada6f9ec177912b633d7a9d868305af2`

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · 281056.0 | cscg-qh04 · 1 × RTX 4090 | 21.706 | `07531483e5d69af1aa7f251ca03e4532e2e6356d564942199edc2801edb6a885` |
| [Jittor](https://github.com/King-Wood-Shen/jittor/commit/3a9468f077911662105efcc468757c28ba9aca9a) · 281347.0 | cscg-qh04 · 1 × RTX 4090 | 53.615 | `7efd6f3cb244a076c4a3429ccb0b9cd9c254843448a552ef0758b25d28cda954` |

Both Steps verified the same 24 model files and COCO image. Swift and Jinja each used 220 input positions and generated 128 tokens. Input IDs, initial embeddings, generated IDs and all 38,847,488 finite scores matched bit for bit across runtimes.

Step 281058.0 stopped during dependency setup. Step 281059.0 passed the official assertion but diverged on token 10. Layer captures isolated the first difference to resampler attention. The first batched projection fix passed a synthetic regression but step 281269.0 diverged at token 5. Captures of actual inputs showed that native linear folds transposed rows when its weight slice keeps the gradient flag. The revised CUDA path checks the original parameter, folds those rows and adds bias after BF16 rounding. Step 281345.0 matched both projected tensors and the attention output exactly and passed the new regression on both runtimes.

Native Transformers 4.56.2 and candidate 4.51.3 used the same pinned test. The candidate used a private subclass check and the linked Jittor modules. Both FlashAttention libraries and 17 build records retained their hashes. The candidate recorded 9,216 attention hits, no misses and zero backend fallbacks. This result covers the configured image request only.

[JSON](f-astra2-minicpmv45-l2-20261220.json) · [L1](f-astra2-minicpmv45-image-20261219.en.md)

## Measurements across different GPUs

Native step `283887.0` completed before candidate step `283887.1` timed out. Only the candidate ran again in `284307.0`, with zero fallbacks. Each step used one RTX 4090 with two warmups and five synchronized measurements per template. Median Swift and Jinja times were 7.515 and 7.565 seconds on native and 8.516 and 8.513 seconds on the candidate. The jobs used different physical GPUs. The same-device check failed and L4 remains open. [JSON](f-astra2-minicpmv45-separate-20261221.json)

[Same-GPU L4 measurements](f-astra2-minicpmv45-l4-20261221.en.md)
