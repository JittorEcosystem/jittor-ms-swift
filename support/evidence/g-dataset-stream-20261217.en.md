# Qwen2-7B streaming dataset inference on CUDA at L1

[`tests/infer/test_main.py::test_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_main.py#L18) · `Qwen/Qwen2-7B-Instruct` · `AI-ModelScope/alpaca-gpt4-data-zh#10`

The original Transformers backend streamed ten frozen requests. Native PyTorch and Jittor each used one RTX 4090 and completed all ten requests. Each JUnit report records one pass with no failure, error or skip. The first Jittor step 268957.0 exited before model loading after rebuilding jit_utils. A restart in the same job passed without fallback. The original contains no numerical assertion. This review adds L1 only and leaves the full acceptance count unchanged.

| Backend | Step | JUnit SHA256 |
|---|---|---|
| PyTorch | `247520.0` | `9dbbbe9e6bfb6b5b93400cd50df42002b0ca26c3d7281e71bbc48fe31808b6bf` |
| Jittor | `268957.1` | `15ca6d3223e5f8220b3fbae8fe84d720a882ed41f1a74e3e4abc9843db8ff1fa` |
