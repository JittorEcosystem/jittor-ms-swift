# Nemotron official unit: accepted recorded CUDA configuration

`tests/llm/test_custom.py::TestCustom::test_custom_model` completes all applicable GPU levels for MS-Swift `ff512877`, exact model revision `825c56c2ea1b022983c40221cda2b8189b0fdda4`, FP16, RTX 4090 and the public `torch_sdpa` profile of published source `1753e7c`. A has43complete GPU nodes and65remaining,previously42/66. CPU-only and hardware exclusions are unchanged.

- L1 reuses Native239543.0. Candidate262933.0(qh07,one4090)passes original setup/call/teardown and both default/Jinja requests with the original512-token ceiling and equality assertion.324checkpoint keys,324FP16 CUDA parameters and actual inputs are verified,fallback0.
- L2 reuses Candidate262749.0 and Native241087.0/241107.0/261037.0:the original15-token prefill last-position full-vocabulary array`[1,256000]`is byte-identical,with unchanged atol=rtol=0.01. This does not claim complete generation logits.
- L3 is source-backed N/A:the original inference node has no optimizer,checkpoint or resume.
- L4 uses the same actual GPU UUID in262933.0,two warmups and five synchronized measurements perpath. Default/Jinja latency ratios2.239344938/2.245033817 meet3;both peak ratios0.999135975 meet2.All measured replies match Native. Six original compilationJSON files perCandidate process attest UNFUSE_FMA,no fast-math and the actual profile.

Source is published on the[feature branch](https://github.com/King-Wood-Shen/jittor/tree/support-unit-a-bf16-linear-vendor-20261213);[PR9](https://github.com/King-Wood-Shen/jittor/pull/9)remains a draft,without a core-main merge. This accepts only the recorded configuration. Broad SourceQA is not all green:retained Structure failures,the NativeCore strict-CUDA/CPU-code boundary and two Smoke timeouts remain explicit. Two auto-flush failure markers are under a separate focused traceback replay. They are not converted to passes,and this does not certify the whole source tree,default installation or another backend.

[Per-level evidence and hashes](a-nemotron-scoped-gpu-accepted-20261214.json). Earlier failures remain in the[operator record](a-operator-localization-20261212.en.md).
