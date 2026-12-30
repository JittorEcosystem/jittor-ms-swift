# LoRA application startup and shutdown

[tests/app/test_app.py::test_lora](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/app/test_app.py)

Each backend used one RTX 4090 with swift/test_lora and Qwen/Qwen2.5-7B-Instruct. All four shard hashes matched. The Jittor deployment worker installed the offline asset resolver on startup. The original test and assertions were unchanged. A plugin started Gradio in nonblocking mode and closed the service after checking the live page.

Both /v1/models and the UI returned HTTP 200 on both backends. Both pages contained 70,167 bytes. Both JUnit reports show one pass with no skips. L1 covers startup, readiness and shutdown. The test sends no generation request. L2, L3 and L4 do not apply.

Jittor 2.0.2 (f6cb73465) loaded the model on cuda:0. The first process exited after rebuilding jit_utils before the app launched. The retry passed in the same Step, which took 593 seconds in total.

| CUDA | Step | Host | JUnit SHA256 |
|---|---|---|---|
| PyTorch | `248965.0` | cscg-qh04 | `aa02eaa0d7d5b65cf1cb22ff4e0b1ad80adfdf869bec7fddc73e16d7a1b5a927` |
| Jittor | `306572.0` | cscg-qh11 | `176498817540f614985f9ed86a1bd9694831c4255e93fa3fb231cb4ed6ca74ca` |

`test_app.py` SHA256 `61daf6d7b36250ada10c29a6809978727fd9dfcce1b2750bee38f4f5a8094477`
