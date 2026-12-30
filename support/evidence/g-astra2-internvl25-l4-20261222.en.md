# InternVL2_5-4B · CUDA L4

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff512877/tests/test_align/test_lmdeploy_vlm.py) · [L2](g-astra2-internvl25-4b-20261219.en.md) · [JSON](g-astra2-internvl25-l4-20261222.json)

Step `290138.0` ran both paths sequentially on the same RTX 4090 on qh13. The job and step exited successfully. Each path reused its own loaded engine for seven calls to the original Swift `_infer_image` helper. The candidate used the isolated L2 attention and projection kernels with automatic graph replay disabled. All 14 replies matched the archived reference `287279.0`. The candidate recorded zero backend fallbacks.

CUDA synchronization bracketed each call. After two warmups the median of five calls was 709.57 ms for PyTorch and 689.45 ms for Jittor. The candidate to native ratio was 0.971651 against a limit of 3. Candidate warmups took 1.871 and 0.695 seconds. The latency result covers warm inference only.

Device memory sampled every 20 ms across each process peaked at 21,480 and 22,200 MiB respectively. The ratio was 1.033520 against a limit of 2. Sampling can miss shorter peaks. This result covers one Swift image request with TurboMind text generation. Pipeline performance and default installations remain unverified.
