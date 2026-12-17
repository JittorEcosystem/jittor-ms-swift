# A 组 Ray teacher-output 原例 / A-group Ray teacher-output original

固定上游 / Fixed upstream: [MS-Swift ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)。节点 / Node: `tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`。

## 中文

复用既有 GPU 证据，没有新运行。独立原生 PyTorch Step `190689.51` 和 Jittor Step `190689.52` 均为 `COMPLETED 0:0`，在 qh08 各使用一张 RTX 4090，原例 setup/call/teardown 均通过。两侧实际返回的 `out.topk_logprobs`（float32）和 `out.topk_indices`（int64）都是 `cuda:0`、形状 `[1,5,3]`；各15个值完全相同，共30个标量，候选 fallback 0→0。观察器只在原例返回后显式复制数据到主机作序列化。

测试源码 SHA256 为 `a2d4c43ef0b2e2aa0bb58f1e7da1d4a57a55f3918dfeda29aaaf17bdd86e956b`。生产模块 `swift/ray/megatron/gkd_trainer.py` SHA256 为 `d8fc9f73347ade295a28fb354e0be3476f0652f0f1e93d1d49ca9aadf895dedd`，与两侧记录一致；两侧各532个 Swift 源文件的运行前后清单均一致。候选 Torch 入口实际指向 Jittor compat shim，framework/compat 固定提交为 `507742d6c03fcad9a8609d078811dc5c4f7eea00`；原生入口属于独立 PyTorch 安装。

适用性：原例从 Python 列表构造不请求梯度的教师输出，只检查 raw_len=5、topk=3 的形状和 labels=None，没有模型参数、优化器、checkpoint 或恢复，L3不适用。原断言没有测速、吞吐或显存要求，本记录也不宣称加速或省显存；按[CUDA 验收规则](../../docs/testing.md#cuda-acceptance-v2)，本节点 L4不适用，不能计为性能通过。旧通用“待性能审查”台账原文已备份。已有CUDA L1/L2保持，聚合计数不变。

范围仅限本节点、历史固定runtime及私有默认CUDA设备/驻留观察器；不证明当前默认安装、完整Megatron训练、CP>1拓扑或其他节点通过。A150整体尚未完成。

## English

This record reuses retained GPU evidence without a new run. Independent native PyTorch Step `190689.51` and Jittor Step `190689.52` both completed with exit `0:0`, each allocated one RTX 4090 on qh08. Setup, call and teardown passed for the original node. Returned `out.topk_logprobs` (float32) and `out.topk_indices` (int64) were actually on `cuda:0`, both shaped `[1,5,3]`. All15 values per tensor matched exactly, totaling30 scalars; candidate fallback stayed0→0. The observer explicitly copied values to the host for serialization only after the original returned.

The test SHA256 is `a2d4c43ef0b2e2aa0bb58f1e7da1d4a57a55f3918dfeda29aaaf17bdd86e956b`; the production module `swift/ray/megatron/gkd_trainer.py` SHA256 is `d8fc9f73347ade295a28fb354e0be3476f0652f0f1e93d1d49ca9aadf895dedd`, matching both reports. Each report records532 unchanged Swift source files before and after execution. The candidate Torch entry resolves to the Jittor compat shim at framework/compat commit `507742d6c03fcad9a8609d078811dc5c4f7eea00`; the oracle resolves to an independent native PyTorch installation.

The original constructs teacher outputs from Python lists without requesting gradients and asserts raw_len=5, topk=3 shapes and labels=None. It has no model parameters, optimizer, checkpoint or resume, so L3 is inapplicable. It has no timing, throughput or memory requirement, and this record makes no speed or memory claim. Under the [CUDA acceptance rule](../../docs/testing.en.md#cuda-acceptance-v2), L4 is inapplicable to this node; this is not a performance pass. The former generic pending-performance wording remains in the private backup. Retained CUDA L1/L2 and aggregate counts are unchanged.

Coverage remains limited to this node, the historical pinned runtime and the private default-CUDA placement observer. It does not certify the current default installation, full Megatron training, CP>1 topology or other nodes. The full A150 inventory remains incomplete.

## 原件索引 / Raw evidence index

Raw files are retained outside this repository in the A worker archive. The audit `evidence/desktop-ray-build-retained-applicability-20261208.json` has SHA256 `ef6235ceaed4ff294a07b46f9688b81a26771490be2dbfab18f3fad3b6cbde5a` and preserves the prior ledger row.

| Artifact | SHA256 |
|---|---|
| `oracle-build-cuda.json` | `c3ad662b051f79b709f26b147373908c453ccc67348169f883a14797a16bcdfa` |
| `candidate-build-cuda.json` | `3383076395750c308b010d541a53f624ce1e78a9a78446e361653258e6f44922` |
| Both per-node CUDA device traces | `dfaccc7b3407d6762afa00d452999efaafec6b72c9b7449566ef0176341362fb` |
| `190689.51-terminal-native.json` | `1626442433a844172272ab6c12164ff0b59ca7e98178dd89a80fa4a4a8619fc7` |
| `190689.52-terminal-l2.json` | `6234050d87fc2e25a7b60bb9e19758700e068c60ebc8f42d30110a96b8c43e2d` |
