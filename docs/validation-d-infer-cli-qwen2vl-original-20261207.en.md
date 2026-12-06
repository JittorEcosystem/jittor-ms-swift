# Group D Qwen2-VL CLI original validation boundary

Pinned source: [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), [`tests/infer/test_main.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py). The [support evidence](../support/evidence/d-infer-cli-qwen2vl-original-20261207.en.md) has the same scope.

| Original node | Observed execution | Effective scope |
|---|---|---|
| `test_cli_jinja` | Step `243440.0`, cscg-qh06/s2, one RTX 4090, `cpu8,mem64G,gpu1`, `1 passed, 1 warning in 14.27s`, Slurm `COMPLETED 0:0` | Explicit Jinja template; frozen `Hello` produces a nonempty reply, then `exit` |
| `test_cli` | Step `243442.0`, cscg-qh06/s2, one RTX 4090, `cpu8,mem64G,gpu1`, `1 passed, 1 warning in 10.75s`, Slurm `COMPLETED 0:0` | Default Swift template; the same frozen interaction produces a nonempty reply |

Both used the five exact Qwen2-VL-7B-Instruct shards, the private Transformers fixture bridge, and the `Hello`/`exit` input with SHA256 `57f97677b26e9f0cffd4654296f0da92284dfc17cf2d07cde6d1a925ce644781`. Physical GPU UUIDs were `GPU-6fd1a026-ac64-eea5-bf24-8f267ef29efa` and `GPU-c7472e09-955b-7640-6cfd-b308890d9721`. Each 500 ms process-tree sampled memory peak was 16,310 MiB; neither is an exact transient peak.

The source tests have no explicit numerical assertion, so credit is limited to the observed one-turn text CUDA functional L1. Image and dataset inference, independent Jittor reference, quality L2, and performance L4 remain open. Training/resume L3 does not apply. The off-repository acceptance record has SHA256 `d13e68c54c13147f32c6f7bdbf9f37caa6a8942eb3496d07a9d623e09240c89c`.
