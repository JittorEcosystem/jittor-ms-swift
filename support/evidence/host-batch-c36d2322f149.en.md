# ModelScope Hub · CPU L1

The unmodified upstream function loaded the local Qwen2.5-Math-1.5B-Instruct processor with model weights disabled. The native function completed. Jittor passed pytest setup, call and teardown. The upstream function calls `get_model_processor` and unpacks its result without asserting numerical or content equality. Both sides completed the original case, which counts toward host functional acceptance. The returned objects were not compared. No CUDA credit.

[test_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py) · SHA256 `8d3554febad9553322f491b7d8243c6cb5773811bbb61f3d8b65a9b5eaf6a8b7`

## host-c36d2322f149

JUnit SHA256 `c36d2322f149845bb1015947eeea61d73e880160a073063dae86c79c10a3b9d7`

JSONL SHA256 `f163a5c17363fa2c5c664080a71451d82acc05611601e2b54240640f4136be3d`

Native receipt SHA256 `edeb2afe6b2c7c2bc7396ef5375915b11068dd49b4deeb4c714026813ba2feab`

- `tests/general/test_model.py::test_modelscope_hub`
