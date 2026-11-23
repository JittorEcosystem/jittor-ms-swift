# LoRA merge: bounded CPU export and reload

The fixed [Swift `merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) calls `swift export --adapters <checkpoint> --merge_lora true`. This run resolved only the checkpoint placeholder to a Qwen2-0.5B SimPO LoRA checkpoint after four training steps. Swift used the fixed source revision. The program ran on **CPU**, with CUDA disabled, although its compute allocation included one GPU.

The public export completed, wrote a merged model, and a separate process reloaded it for inference. The merged artifact did not retain a live adapter file. On one fixed two-token input, full-sequence FP32 logits from the original adapter and merged model had maximum absolute error 2.10e-5 and maximum relative error 1.86e-5, within the declared absolute tolerance 3e-4 and relative tolerance 1e-3; top-one predictions matched. Export, reload and enclosing program exited zero.

This is a selected **CPU** configuration, not a CUDA pass or a whole-model/whole-device claim. A previous CUDA attempt failed before export at a cache-integrity guard and remains a failure. The older CUDA historical result uses a different adapter and source revision; it is preserved separately. Raw logs, private paths, job identifiers and internal hashes remain outside this repository.
