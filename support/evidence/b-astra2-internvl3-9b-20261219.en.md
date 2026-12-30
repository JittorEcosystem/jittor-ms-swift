# OpenGVLab/InternVL3-9B · configured CUDA L1

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `OpenGVLab/InternVL3-9B` · `68add6218116b39337aeb33c303b964e44faf7f2` · Transformers 4.51.3 · BF16

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278883.0` | cscg-qh06 · 1 × RTX 4090 | 17.808 | `9d46afe4e3b46bef44e653e6b914705219ad545f1273512404b285994fd1092e` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/47ed94595d607460bf0f3c5d0ec88ea5dec080a6) · `278956.0` | cscg-qh06 · 1 × RTX 4090 | 349.358 | `f9acbf20e0662900be27de88df0332cadd6bf97d0f7f228d0e02c32c0bd70b74` |

Each run passed one test with no failures, errors or skips. Each Step verified 25 files and matched the transfer receipt to its own job. Pytest setup supplied names imported at script entry. The test file digest stayed unchanged. Both Swift and Jinja ran two turns. The Jinja system message, original cat.png digest and reply equality assertion were preserved. The candidate used JT_PARA_OPT_LEVEL=4. Flash Attention was inactive. SDPA recorded 3,696 calls without a flash backend.

The candidate used an issubclass check in a private Transformers copy, cuBLAS 12.4.5.8 and cuDNN 9.19.0.56. The Jittor backend fallback counter was zero. Final replies matched within each run. Their digests matched across runs. Layer-level numerical parity, quality and default installation remain unverified. See the [run record](b-astra2-internvl3-9b-20261219.json).
