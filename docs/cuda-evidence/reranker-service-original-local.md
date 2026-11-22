# Reranker service: selected original entrypoints

The fixed [official directory](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker) contains the three entrypoints below. The scripts themselves were unchanged. They ran with a task-local Swift implementation snapshot based on `85427a82bd080c7886c3023ed6cb3e917e3df116`, Torch 2.7.1+cu128, vLLM 0.10.1, and Transformers 4.56.2. Computation used one NVIDIA CUDA GPU per Step through the Torch/vLLM backend; this record does not claim Jittor core execution or the repository default installed pins.

## server.sh

Original BGE `BAAI/bge-reranker-v2-m3` FP32 service: Step `194866.773`, one GPU, `COMPLETED 0:0`. The server exposed `/v1/models` and accepted `/v1/chat/completions`. An independent native Transformers CUDA reference ran at Step `194866.777`, one GPU, `COMPLETED 0:0` on the same 12 token IDs. Service score `0.9858176112`, reference score `0.9858174920`, absolute error `1.1920928955078125e-7` within `0.001`.

## client.py

The official BGE client `__main__` ran against the service at Step `194866.784`, one GPU, `COMPLETED 0:0`. The HTTP response included the expected model and score. This client shares the BGE service configuration above; it is one additional official entrypoint, not an additional model configuration.

## client_generative.py

The official generative client used `Qwen/Qwen3-Reranker-0.6B` BF16 at Step `194866.803`, one GPU, `COMPLETED 0:0`. The independent native PyTorch comparison used the same 80 token IDs: service score `0.05878473445773125`, reference `0.058700431138277054`, absolute error `8.430331945419312e-5` within `0.01`. The HTTP response included the expected model and score.

## Necessary task-local patch and limits

The tested Swift change was confined to `swift/arguments/deploy_args.py`: it accepts an optional `gpu_memory_utilization` alias, validates its value in `(0, 1]`, rejects a conflicting `vllm_gpu_memory_utilization`, and maps the alias to that prefixed field. For `task_type=generative_reranker` with `model_type=qwen3_reranker` only, it enables `vllm_enforce_eager`. The original unprefixed argument failed before this fix; the Qwen3 CUDA-graph attempt produced score `0.07303153` against reference `0.05870043`, beyond `0.01`. Those failures remain recorded as failures. The task-local patch is reproducible as this specified change, but the target personal Swift branch was **not verified as remotely delivered**, and this record does not claim that it is integrated in the pinned Swift release.

These are three selected official entrypoints across two model configurations on the tested runtime. Inference training and recovery do not apply. Public synchronized performance and a Jittor-core run were not measured. Other models, runtimes, and earlier failures remain outside this pass.
