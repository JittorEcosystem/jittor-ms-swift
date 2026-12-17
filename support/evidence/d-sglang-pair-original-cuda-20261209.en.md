# Group D SGLang: original interactive and full-batch functions

[中文](d-sglang-pair-original-cuda-20261209.md) · [English](d-sglang-pair-original-cuda-20261209.en.md)

The pinned [ff512877 originals](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_sglang.py) complete in separate candidate Python/Slurm Steps, each with JUnit1passed. Job and both compute Steps completed0:0. Existing independent native results are reused.

| node ID | Native reused | Candidate compute Step | Original workload and result |
|---|---|---|---|
| `tests/infer/test_sglang.py::test_infer` | `241860.0` | `251808.0` | Original `Hello\nexit\n`, stream=True, max_new_tokens2048;10CUDA forwards,7stream chunks, noNone; nonempty greeting “Hello! How can I assist you today?”, finish=stop |
| `tests/infer/test_sglang.py::test_engine` | `241859.0` | `251808.1` | Original20full conversations twice, max_tokens1024;118CUDA forwards, actual20+20responses, all normalstop with none missing;7and5nonempty continuations,28empty replies |

Gold assistant messages remain in the original conversations. Batch texts are continuations and include inaccurate historical assertions; this batch grants no factual/content-quality credit and adds no nonempty assertion. Native output prints only the first five responses from each round; no all40 native text/probability equality is claimed. The interactive original separately verifies a meaningful greeting before exit. Original tests, request counts, generation limits and assertions are unchanged.

qh04/s1 allocated one RTX4090 and8CPU/96GiB, physicalGPU3/logicalcuda:0 for both Steps. Every actual model worker has170packed BF16 CUDA parameters and float32 CUDA logits; all128observed forwards have worker fallback0. The recorded private Jittor/compat2.0.2 site, SGLang0.4.6 and Transformers4.51.1 reuse the [single-GPU adapter](../../docs/cuda-evidence/sglang-demo-201406.md) and [formal streaming result](d-sglang-stream-original-cuda-20261209.en.md): tensor-native attention, pytorch sampling and serial scheduling. Default context_lengthNone, selected context32768 and mem_fraction_static0.88 are retained. The exact model/CSV identities match the previous batch and were rehashed at runtime; receipts preserve real worker, input and return-field evidence.

The Job took19m03s; interactive Step14m37s includes cold compilation, followed by4m26s for the batch function using the same exclusive job cache. The500ms sampled process-tree peaks22,228/22,742MiB may miss transients and are scheduling evidence only. Independent output/logits numerical L2 remains unmeasured; the originals have no numerical reference/assertion and no extra matrix is imposed. L3 is inapplicable without training/recovery; L4 is inapplicable without an original/requested benchmark or performance claim. Default pins remain unverified. [Machine-readable acceptance](d-sglang-pair-original-cuda-20261209.json) lists raw hashes; private receipt SHA-256 `10959be083cdaca3abb2f0e3b8a23e70610c4b3d795b3f2e43f32175c27e69f1`.

This adds two CUDA L1 nodes and two deduplicated original-function records. Together with the previous streaming node, all three SGLang inference functions have functional coverage; original ARC-c evaluation remains pending. Current balanced D scope has11/18GPU configurations covered and7remaining, plus5CPU-only nodes not scheduled; official skips0. Reward8192-block quality does not cover its32768-block default. The old candidate NF4 run completed quantization and pytest but its persisted artifact lacks quantization state and remains unaccepted. The group is incomplete.

D original NF4 export: native243388.0 / candidate251853.1; complete state restored, CUDA L1 +1, current D12/18GPU scopes covered,6remaining. [Evidence](d-vlm-nf4-original-cuda-20261209.en.md).
