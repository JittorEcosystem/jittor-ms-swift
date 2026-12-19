# MiniCPM-V 4.5 image description · repaired CUDA L1

`tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

`OpenBMB/MiniCPM-V-4_5` · `fdf79bdaada6f9ec177912b633d7a9d868305af2` · [SHA-256](f-astra2-minicpmv45-image-20261219.json)

| Step | CUDA | Transformers | JUnit (s) |
|---|---|---|---|
| PyTorch 2.13.0+cu130 · `276193.0` | qh04 · 1 × RTX 4090 | 4.56.2 | 21.802 |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/6e97e638f7ae78bebc7da1ccbe6a09af45f85abd) · `278250.0` | qh04 · 1 × RTX 4090 | 4.51.3 | 93.313 |

Each run passed one test with zero failures, errors or skips. Each Step verified 24 files at the same revision and checked both reads of COCO val2017 image 000000039769.jpg. The upstream prompt, generation configuration and exact equality assertion for the two responses were retained. All four inputs shared the same 220 IDs. Responses matched within each backend and differed across backends. Only L1 is counted.

The candidate used `CUDA_LAUNCH_BLOCKING=1`, BF16 and disabled automatic and asynchronous flushing. Slurm exposed one GPU even with the script’s four-device visibility setting. Sampled memory peaked at 19,150 MiB. Backend fallback count was zero. FlashAttention recorded 9,216 hits and both extension digests matched before and after the run. The Welford kernel source cache recorded 169 hits.

The two paths diverged in `276794.0`. Initialization of storage-free weights failed in `278160.0`. The repaired branch avoids writing to meta parameters and supports optional attention mask dtype queries. The private Transformers copy uses a subclass check to identify modules. Retained records include timeout `278194.0` and the old digest check failure after relinking in `278248`, which had no compute Step. Default installation, asynchronous execution, cross-backend numerical alignment and the video case remain outside this result.
