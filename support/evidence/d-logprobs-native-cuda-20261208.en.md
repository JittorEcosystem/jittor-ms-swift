# Group D logprobs native CUDA reference stage

> December 9 update: this is the earlier native reference stage. Both candidate originals are now complete; see [later acceptance](d-logprobs-original-cuda-20261209.en.md). This historical page adds no duplicate count.

[中文](d-logprobs-native-cuda-20261208.md) · [English](d-logprobs-native-cuda-20261208.en.md)

This batch records complete original-function passes on independent native PyTorch only. The independent Jittor side remains open. It adds no paired-backend pass, fully accepted node, probability-value comparison or performance credit. Earlier 32-token capacity probes are not official passes.

The fixed upstream is [MS-Swift 4.5.2 ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_logprobs.py). Test-file SHA-256: `325e97af184702af9c09867a5cb77c174f8ff2f3d7b47a86b8662ad706d2ee12`. The BF16 model is Qwen/Qwen2-7B-Instruct at revision `39693e977abe9d530648468641ad032a02ba93f7`; all four shards, totaling 15,231,271,872 bytes, were verified inside each actual Job. A private pytest fixture only calls the original module's `_prepare('transformers')`; fixture SHA-256: `f4f0d75a999b812f05d62eb5ba917b22ef344c43ebc77361630ba65abba09d7b`. This fixture is not part of the default installation.

| Official node ID | Native Step | Original consumption | JUnit | Actual GPU |
|---|---|---|---|---|
| `tests/infer/test_logprobs.py::test_infer` | `247332.0` | Two nonempty responses, 367 generated tokens | 1 passed | qh09, one RTX 4090, Slurm physical index 6 |
| `tests/infer/test_logprobs.py::test_stream` | `247338.0` | First stream only, 324 generated tokens | 1 passed | qh09, one RTX 4090, Slurm physical index 6 |

Both Jobs/Steps completed 0:0. The original RequestConfig retains temperature=0, logprobs=True, top_logprobs=2 and unset max_tokens; the streaming case retains stream=True. The actual payloads load no 32-token stopping plugin. Native loading logs specify BF16 and device_map=cuda:0, and each tracked scorer process reached a sampled GPU peak of 15,262 MiB. Sampling can miss transients. These runs insert no per-parameter/logit device hooks and record no separate EOS IDs or per-request generated lengths. They establish no raw-probability or cross-framework numerical alignment.

The streaming original consumes only gen_list[0]. Its unawaited-coroutine warning remains; the second stream and asynchronous API are not certified. Runtime/fixture conditions, consumption boundaries and prior failures remain explicit. Training/resume and performance benchmarks are not validated; speed and sampled memory inform scheduling only.

Frozen acceptance-receipt SHA-256: `3ca2a2e28dbcdc953c6700e12cc5dd9bacc408e75a97102e64edc13d2c995f04`. Raw JUnit, console, asset and process-observer receipts remain private. JUnit SHA-256 values are `3372f4b36ff298e6caee424907790b39c9787a0b5fd23f4862da61df40e9d0f8` and `2a7db6e76b9b6dd8dbc86785cff7b699f53e4aa2cf3e3faa510c3a28fb00d6f4`, respectively.
