# Swift multiple adapters: complete original CUDA state parity

[中文](c-multiple-adapters-l2-cuda-20261209.md) · [English](c-multiple-adapters-l2-cuda-20261209.en.md)

The unchanged ff512877 test_swift_multiple_adapters passes every original phase at native Step251409.0 and candidate Step251417.4, each on one RTX4090. All120 original isclose calls retain both complete actual-dtype operands:240 independent float32 state operand pairs have identical value-byte SHA256 hashes. Candidate fallback remains zero. Actual candidate source is c78fb259437ad0a6d1dcef35aa9b701aa3c60271.

The original complete SbertConfig model, deepcopy, query/key/value LoRA, feed_forward_chunk Adapter, save paths, adapter selection and reload assertions remain intact. Every one of the120 original asserted LoRA/Adapter states is initialized from genuine native values before original serialization. Replay writes live base_model named parameters and verifies the state retained those values. The capture source is retained separately from the replay source. The numerical scope covers all original adapter-state operands; the original has no base-model forward, gradient, optimizer trajectory or performance assertion.

The home quota outage required compute-local result files. All18 files were streamed and SHA256-checked before job release; the stream and acknowledgement Steps each requested zero GPUs. Parent and actual original Step both completed with exit0. Existing L1 is reused without double counting; one L2 is added and the existing accepted CPU node moves to the GPU column. Group C is24 CUDA plus64 CPU,88/101 overall; existing CPU evidence remains and no total node is added. The complete C GPU goal and runtime release remain open.

`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters`

[Evidence / 证据](c-multiple-adapters-l2-cuda-20261209.json) · [Capture](../../tools/unit_multiple_adapters_cuda_l2/capture/run_gpu_fixture.py) · [Replay](../../tools/unit_multiple_adapters_cuda_l2/replay/run_gpu_fixture.py) · [Comparison](../../tools/unit_multiple_adapters_cuda_l2/compare.py).
