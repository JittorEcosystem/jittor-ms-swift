# Dataset loading · Host L1 passed

[`tests/general/test_dataset.py::test_dataset_info`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_dataset.py#L72)

The original test requested swift/self-cognition#500. An offline resolver read 108 rows from the pinned JSONL file for the official loader. The test source and assertions were unchanged. Pytest setup, call and teardown passed. JUnit recorded one pass with no failures, errors or skips. Slurm step 303483.0 exited successfully. An independent PyTorch 2.11.0 host run passed the same test on identical input bytes with CUDA hidden. Pytest exited with code 0 and JUnit recorded one pass. Both execution and JUnit digests were rechecked. The pinned _test_dataset calls load_dataset and accesses returned entries 0 and 1. This completes the host functional case. The case has no row comparison, training or performance assertion. No row equivalence or CUDA credit is claimed.

| 2026-12-25 | SHA256 |
|---|---|
| test_dataset.py | `1ab67b752b2d9ceb4b2b6437b84db39c84271b3fd4113f7c7f717e66a1fa39cf` |
| self_cognition.jsonl | `e7b66784f02361cfa0ad4635dae12c0f810d197c22ac89a4b7837195dc4b7b23` |
| junit.xml | `33df50fbd2f52e1b40a3eda1654fe581c0a4a5f3c3f9811e5c3c4e6b51f926af` |
| execution.json | `980d12f652d0187c9f0372c7c5a64fb22c77c04bf07ce5226935f05c35b8c849` |
| PyTorch junit.xml | `19bd8535bdd0fa33981414d003853307fcf0834e3eb27d5e5bbb22df05afd9b3` |
| PyTorch execution.json | `fbcdfa93861a20acb96c401a69591944cc502bab49c7a2b0d882975222ea065e` |
