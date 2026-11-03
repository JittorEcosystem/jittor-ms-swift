# CUDA-19: cached-dataset export and training

Public `swift export --to_cached_dataset true` exported four fixed samples; public `swift sft --cached_dataset` then completed two LoRA steps on an RTX 4090. Export used native Torch on CPU; training used real Jittor CUDA. CPU export is not counted as CUDA training.

- Tested downstream source: `JittorEcosystem/jittor-ms-swift@f5c8e713d59e63499fdac6d5bab0bb50813a7f00`; measurement scripts: `f1830388f1522c745071ac929be0a85ae1fbe1be`.
- Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`; installed core and compat `0a23c2410cf3571e15200466b4caf4019f90d8cf`, with VCS/RECORD checks. The current integrated 77236a recipe remains unchanged and is not covered by this run.
- Qwen2-0.5B; CPython3.11, CUDA12.2.140, g++11.5, SM89. Four-row input SHA256: `f38c72953cf933f85bf12abd50d56ed5d7fe1ec13d4a5952c1d2296fec5a65af`.
- Export job152669 produced a real cache. Its first auditor wrongly required input_ids/labels in the raw cache and failed; that assertion was corrected. Actual columns are messages/dataset/lengths, with lengths31/28/29/29; the materialized LazyLLMDataset inputs and labels were audited separately with hashes and positive supervision.
- Train job152927: COMPLETED0:0 in3:46; actual cache branch, four tokenized samples, two CUDA optimizer steps; losses3.8273692/2.4723678, grad norms86.16325/76.84506 and192 changed LoRA tensors.
- The original FP32-weight/default-fp16 run had nonfinite gradients. The passing configuration explicitly uses fp16=false, bf16=false, gradient_checkpointing=false and adamw_torch. Original failures are retained.

Scripts: [tools/task_cached_dataset](../../tools/task_cached_dataset/). Raw JSON/logs, weights and data remain external; evidence hashes are in the [configuration ledger](../accepted-configurations.json). This bounded functional result does not establish other models, dtypes, resume, multi-GPU or numerical parity.
