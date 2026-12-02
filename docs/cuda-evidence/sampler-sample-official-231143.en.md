# Official model-generated sampling on CUDA

The run used Swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. The pinned `examples/sampler/sample/sample.sh` used Qwen2.5-VL-3B-Instruct, 16 ModelScope competition_math questions, four candidates per question, a 2,048-token input limit, and a 768-token generation limit. The original Math ORM and Qwen2.5-Math-PRM-7B scored the candidates, with the PRM threshold kept at 0.8.

| Runtime | RTX 4090 | Slurm step | Output |
| --- | --- | --- | --- |
| PyTorch | 4 GPUs | `229283.0` | Exit 0 and 22 preference records |
| Jittor | 4 GPUs | `231143.0` | Exit 0, 16 questions, 64 candidates, 16 ORM and 16 PRM calls, and 23 preference records |

Both outputs parsed as JSONL and contained nonempty chosen and rejected replies. Jittor's coverage checks verified candidates per question and the length of both scoring results. The main process recorded zero backend fallbacks. Sampling is stochastic and the runs used different vLLM and Transformers versions. This result verifies generation, scoring, and output writing. Per-reply and per-score numerical parity remain unverified.

Both vLLM runs used a 0.72 GPU memory fraction, a 2,816-token total context, and 16 concurrent sequences. Both skipped synthetic vision profiling for the text-only dataset. Jittor used eager execution with Triton attention, placed the PRM on the first GPU in the official reward group, and used the [sampling compatibility code](../../tools/task_sampler_cuda). These runtime settings apply to the recorded CUDA configuration.

[中文证据](sampler-sample-official-231143.md) · [Earlier small-model experiment](sampler-sample-qwen2-local.md)
