# Host L1 test record

Ran the original pytest cases offline on CPU with Jittor compatibility enabled. Input files were resolved locally. The original source and assertions were unchanged. Setup, call and teardown passed with exit code 0. Host L1 only. Independent native comparison is pending.

[tests/general/test_template.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_template.py) · SHA256 `e5db9c12c0dab5a18c45497553b202aff1ea872a40500a80c05e72c0d048b8f2`

## host-df65e72080f1

JUnit SHA256 `df65e72080f1bbcf6ac8e53df90f15c7f11e73414e6a9fdeb72ab125366e4280`

JSONL SHA256 `f64d98f93f22ddec20d65be7fa848f0414f73324aa71fea5ed9f10c17c48aae7`

pytest · 1 passed · 13.472 s

- `tests/general/test_template.py::test_llm_dataset_map` · Used the Qwen2-7B-Instruct processor and the original Chinese Alpaca GPT-4 training split. The offline retry passed after enabling local Unix sockets for multiprocessing.
