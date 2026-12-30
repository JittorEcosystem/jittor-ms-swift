# Host L1 test record

Ran the original pytest cases offline on CPU with Jittor compatibility enabled. Input files were resolved locally. The original source and assertions were unchanged. Setup, call and teardown passed with exit code 0. Host L1 only. Independent native comparison is pending.

[tests/general/test_dataset.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py) · SHA256 `1ab67b752b2d9ceb4b2b6437b84db39c84271b3fd4113f7c7f717e66a1fa39cf`

## host-2660795de229

JUnit SHA256 `2660795de229ce335d21702c73c886161160fa2495db07efac0ebe7776a8959c`

JSONL SHA256 `63e039b9e78afa092eb88be141b592b4daf2bcc42ad98874b663060134f686cf`

pytest · 2 passed · 17.101 s

- `tests/general/test_dataset.py::test_kto` · Used both original KTO Parquet shards.

- `tests/general/test_dataset.py::test_cls` · Used the HC3-Chinese baike subset with the original preprocessing.
