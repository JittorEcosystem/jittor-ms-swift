# ModelScope Hub · CPU L1

官方原函数离线加载 Qwen2.5-Math-1.5B-Instruct 处理器，关闭权重加载。原生端直接调用成功，Jittor 端 pytest 的准备、执行和清理均通过。原函数只调用 `get_model_processor` 并解包返回值，没有数值或内容断言。两端均完成原例，计入主机功能验收。未比较返回对象的内容，不计入 CUDA。

[test_model.py](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py) · SHA256 `8d3554febad9553322f491b7d8243c6cb5773811bbb61f3d8b65a9b5eaf6a8b7`

## host-c36d2322f149

JUnit SHA256 `c36d2322f149845bb1015947eeea61d73e880160a073063dae86c79c10a3b9d7`

JSONL SHA256 `f163a5c17363fa2c5c664080a71451d82acc05611601e2b54240640f4136be3d`

Native receipt SHA256 `edeb2afe6b2c7c2bc7396ef5375915b11068dd49b4deeb4c714026813ba2feab`

- `tests/general/test_model.py::test_modelscope_hub`
