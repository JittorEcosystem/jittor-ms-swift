# test_midashenglm · CUDA L1/L2

`tests/test_align/test_template/test_audio.py::test_midashenglm` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `ce21829b526f1f4b59831ca7918d3af6f62fbb236585e85a0e39548c8e5e2cb9`

`mispeech/midashenglm-7b` · `64d40b767071414730dc9db21f1f97bcd1e4cc9c`

The original test passed once per backend without skips. Slurm constrained device access. All 532 upstream digests remained unchanged and the candidate recorded zero backend fallbacks.

The candidate used `CUDA_LAUNCH_BLOCKING=1`. This result covers synchronous execution only. Asynchronous execution and performance remain unverified. The inference test has no training state.

The default and Jinja paths both passed the original fixed caption assertion. The candidate used Transformers 4.57.6. The three warnings concerned deprecated standard library modules imported by audioread.

All logged assistant replies matched exactly.

| Framework | Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---|---:|---|
| PyTorch | 275949.0 | cscg-qh04 · 2 × RTX 4090 | 28.209 | `394123eaf7e4718463318e4038d5dd40fcdb2f870a2533aecda68fd3cfc7f3db` |
| Jittor | 277726.0 | cscg-qh06 · 2 × RTX 4090 | 510.877 | `2cc15ace0bb5b6065931fb70b9ad7cb04e289dbdcf972665e373a051e205c3b0` |

Assistant replies · UTF-8 SHA-256

- PyTorch · `8419c7bb49cbf476169c3dea259915ee6c789ad793e98d197ef59d2c4e0e933e` · `8419c7bb49cbf476169c3dea259915ee6c789ad793e98d197ef59d2c4e0e933e`
- Jittor · `8419c7bb49cbf476169c3dea259915ee6c789ad793e98d197ef59d2c4e0e933e` · `8419c7bb49cbf476169c3dea259915ee6c789ad793e98d197ef59d2c4e0e933e`

[Jittor 9c897de46](https://github.com/King-Wood-Shen/jittor/commit/9c897de4663176b8a7eefe08a29cdd0e0ebe4f58) · official.json SHA-256 `342765bef4e3a9d91c0dad449812bec9931d5c850d8cd1381992bb98615bd84c`
