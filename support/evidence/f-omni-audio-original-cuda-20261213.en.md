# F group Qwen2.5-Omni original audio unit test

Pinned upstream `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, official node `tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`. The original audio, 128-token generation configuration, and `response == response2` assertion were unchanged.

| Stage | Original test result | Actual resource | Boundary |
|---|---|---|---|
| Independent native PyTorch L1 | Step `260902.0`, JUnit 1 passed | One RTX 4090, peak allocated 22,422,848,000 B | Genuine `qwen-omni-utils` 0.0.9 in an isolated dependency environment; no Jittor credit |
| Jittor L2 | Step `261041.0`, Slurm COMPLETED 0:0, JUnit 1 passed | One RTX 4090, peak allocated 22,416,923,136 B | Private runtime entry changes only the audio pool result's in-place `transpose_` to non-in-place `transpose`; the official assertion is unchanged |

Both fetches of the original audio had the same SHA256. Complete JUnit, actual device records and raw logs remain in the worker evidence, outside this repository. The earlier Jittor `260927.0` failed after checkpoint loading when the pool result had the wrong trailing shape at `ln_post`; that failure remains recorded. Training L3 and performance L4 are inapplicable to this original test. This result covers only this source, asset, input and private runtime, and does not certify the default installation or other Omni cases.

[中文](f-omni-audio-original-cuda-20261213.md)
