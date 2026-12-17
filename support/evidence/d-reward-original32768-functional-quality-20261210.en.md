# Group D Reward GPTQ original32768: functional export passes, quality fails

[中文](d-reward-original32768-functional-quality-20261210.md) · [English](d-reward-original32768-functional-quality-20261210.en.md)

This updates phase evidence for `tests/export/test_quant.py::test_reward_model` at MS-Swift4.5.2 [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/export/test_quant.py). It covers the recorded private backend profile and original default workload, without certifying the default installation or the complete node.

| Phase | Actual records | Result and scope |
|---|---|---|
| Complete original export | Native `251902.0`; candidate `253822.0`, one RTX4090 each | Each original has1pass/0failures/0errors/0skips; length32768,256 calibration samples,batch1,seed/data_seed42 and1000 Chinese/1000 English source rows retained |
| Original pressure and serialization | 24 decoder modules and144 full32768 forwards per exporter | 531 serialized keys each;120 arrays each of Q/zero/scale/g_idx, candidate fallback0 and201428992 finite floating values |
| New-artifact frozen500 L2 | Native `251948.0` reused; candidate `254034.0` | Independent real Torch reloads both exports,1000 actual CUDA forwards each,51 parameters and logits oncuda:0; quality fails |

Reference accuracy is0.726, Native0.714 and new candidate0.708. Adaptation delta is-0.006; the unchanged paired-bootstrap95% interval is **[-0.028,0.016]**, below the required-0.02 lower bound. Margin Spearman is0.9767777555. Frozen inputs, all500 row identities/order, chosen/rejected token hashes, finite scores and the new weight binding were independently checked. A completed scoring Step is not a quality pass; samples, seeds and budgets were unchanged.

Native weights SHA: `dffed1823d9db0c28dfcbbe29433574b14e15d693b1f861b5435a9ea5fafb7eb`. New candidate SHA: `6e1566bfe8cbd98fbb6a7ddafe9a36c339b8e9788faa01265d2221c2760ea07a`. Candidate Q/scales still differ from Native; all120 zero and120 g_idx arrays match bitwise. Stored-array diagnostics do not introduce a new quality threshold.

The private profile retains InternLM2's explicit RMSNorm forward and uses SDPA under original32768 pressure plus recorded FP32 mean/rsqrt compatibility. Core base is`38696f73`, existing patch SHA`6fdf2238…`, and this batch's source-identity SHA is`5924706398528da3d995d7efa35257ccbf017f56d7474047fd990906f38d1612`. Original-test, model-source and export-source hashes are in the[structured summary](d-reward-original32768-functional-quality-20261210.json). Original assertions remain; this does not establish these private repairs in current default core pins.

The older[8192-block fixed-artifact quality pass](d-reward-gptq-fixed-500-20261208.en.md) retains its bounded scope. The32GiB attention OOM at`239516.0` remains historical. Original32768 export function is now restored, while original32768 quality still fails: neither a blanket current default-OOM label nor extrapolation from8192 quality is valid.

This expands evidence/workload coverage for an existing L1 node; it adds no duplicate CUDA L1/L2 or complete D node. D remains17/20GPU-applicable complete,3pending,5CPU-only not rerun. L3 is inapplicable to this export-only original; L4 is inapplicable without an original/requested performance benchmark or claim. Raw logs, inputs, weights, full environments and receipts remain outside the repository; only reviewed summaries are published.
