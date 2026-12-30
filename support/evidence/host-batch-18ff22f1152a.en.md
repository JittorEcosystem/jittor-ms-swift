# Host L1 test record

Ran the original pytest cases offline on CPU with Jittor compatibility enabled. Input files were resolved locally. The original source and assertions were unchanged. Setup, call and teardown passed with exit code 0. Host L1 only. Independent native comparison is pending.

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-18ff22f1152a

JUnit SHA256 `18ff22f1152add29ad50fb69a2a9969dc02e8308534a17528f8575dfc513dbb1`

JSONL SHA256 `23d79afc1addc7c06c3e2b77e2fb73edaa368bfec18ace518274e165a74954e9`

pytest · 1 passed · 11.973 s

- `tests/general/test_template.py::test_mllm` · Used the Qwen2-VL-7B-Instruct processor and served the cached cat.png bytes at the original URL.
