# DeepSeek-VL 1.3B · LMDeploy · CUDA L4

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_lmdeploy_vlm.py) · [Jittor 3810d61f8](https://github.com/King-Wood-Shen/jittor/commit/3810d61f85e25ca19983022747ff68e6720ccbca) · [JSON](g-astra2-deepseek-vl-l4-20261221.json)

The FP16 LayerNorm regression at width 1024 passed in `286088.0` before extension compilation timed out. With cached objects, `286146.0` produced a different second reply. Step `286301.0` reproduced the second visual output difference with automatic graph replay enabled. With replay disabled, all 16 encoder and projector comparisons matched the reference. Both replies in `286307.0` matched the 298-character reference.

Step `286315.0` ran PyTorch 2.5.1+cu124 and Jittor 2.0.2 sequentially on one RTX 4090 on qh04. The candidate disabled automatic graph replay. Each process reused a loaded engine for serial calls to the original `_infer_image` with the same cat.png and CUDA synchronization before and after each call. Each side ran two warmups and five timed requests. All 14 replies matched the native reference, with zero candidate backend fallbacks.

Median native and candidate latencies were 302.47 and 313.01 ms. The ratio was 1.034846 against a limit of 3. Device memory sampled every 20 ms over each process peaked at 20,532 and 21,078 MiB. The ratio was 1.026593 against a limit of 2. This configuration met both limits. The candidate was slightly slower and used more memory.

The compute step exited 0. The parent job exited 1 because its postprocessor treated the memory CSV header as a device record. After validating the header separately, all 1,631 native and 2,253 candidate samples matched the same GPU UUID. Cluster and local reviews of the unchanged files produced identical summary digests.
