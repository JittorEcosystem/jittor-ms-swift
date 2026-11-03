# CUDA-20: LoRA HTTP serving

## Accepted configuration

- Downstream repository: `JittorEcosystem/jittor-ms-swift`, unified delivery branch `cuda/adaptation`.
- Tested task commit: `7dfe71988fe05b766082e1f692b9426b767b6194`.
- Upstream Swift: `4.5.2`, source commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.
- Actual Jittor and compatibility candidate: `fa124604ffbca11ec2236b647d0725621d5b1298`.
- Runtime: CPython 3.11, CUDA 12.2.140, g++ 11.5.0, SM 89, NVIDIA GeForce RTX 4090.
- Model: CUDA-05 synthetic one-layer tiny Llama FP32; LoRA checkpoint-3, rank 4 on `q_proj` and `v_proj`.
- Entry: Swift `deploy_main`, official Transformers backend, Jittor Torch shim, OpenAI-compatible HTTP API and Swift `InferClient`.
- Slurm job `152355`: all six fixed requests completed through HTTP and matched direct LoRA text; adapter tensors were nonzero; every direct model parameter was on Jittor CUDA; fallback delta was zero; the maximum direct adapter/base next-token logit difference was `0.0024764537811279297`. Comparator status: `pass`.
- The service received SIGINT and shut down cleanly; Slurm state was `COMPLETED`, exit code `0:0`.

## Evidence and boundaries

Raw runtime reports are retained at `/Users/xinshen/Desktop/master2/清华/jittor/artifacts/cuda-adaptation-board/evidence/CUDA-20/attempt-152355/`. Their SHA-256 digests are recorded in `support/accepted-configurations.json`.

The six greedy response texts are identical because the tiny model stops early; the measured logits difference establishes that the nonzero loaded adapter changes the model distribution. This result covers only this tiny FP32 model, adapter, Transformers serving route and six requests. vLLM is not installed. The compatibility pin `0a23c2410cf3571e15200466b4caf4019f90d8cf` was not tested; the actual candidate was `fa124604ffbca11ec2236b647d0725621d5b1298`.
