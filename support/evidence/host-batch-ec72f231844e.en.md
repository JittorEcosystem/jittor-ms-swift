# Host L1 test record

Ran the original pytest cases offline on CPU with Jittor compatibility enabled. Input files were resolved locally. The original source and assertions were unchanged. Setup, call and teardown passed with exit code 0. Host L1 only. Independent native comparison is pending.

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-ec72f231844e

JUnit SHA256 `ec72f231844e3a0ae522154da0f7e7c0d4d7c0ee277243580710e9c939d2c0bd`

JSONL SHA256 `f62767872964896613d720902f727bcb24ef6cbfa94674ac74d327465fbe14eb`

pytest · 1 passed · 0.469 s

- `tests/general/test_template.py::test_template` · Exercised chat template encoding with the Qwen2-7B-Instruct processor.
