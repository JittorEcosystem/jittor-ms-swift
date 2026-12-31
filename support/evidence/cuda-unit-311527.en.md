# Llama 3.2 1B · CUDA L1 · 311527.0

[tests/test_align/test_template/test_llm.py::test_llama](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

On 2026-12-28, Slurm reported exit 0:0 on cscg-qh10 with one RTX 4090. JUnit reported one pass with no failures, errors or skips. Both turns matched across Swift and Jinja in prompt IDs and responses. The original second-turn equality assertion passed. A visibility guard confined the four-device request to the allocated GPU. All 1,235,814,400 parameters were Jittor Vars on cuda:0. Both parent and worker reported zero fallbacks.

The [isolated profile](https://github.com/JittorEcosystem/jittor-ms-swift/commit/193c434987f986e73cbefa978a36d2a4e488f2d7) used Jittor 2.0.2 and vLLM 0.29.0 with eager single-sequence execution. Asynchronous scheduling, prefix caching, fused block metadata and idle gather optimizations were disabled. Compared with failed Step 311348.0, this run disabled Jittor automatic graph replay. The worker confirmed a zero flag. Layer output and logit digests agreed for the first eight positions of the first turn. vLLM reported an unexpected engine exit during shutdown and completed cleanup.

[Prompt and layer checks](llama32-prompt-311527.json) covered seven Jittor attempts. Within each attempt both templates used identical first-turn IDs and sampling settings. Between 311348.0 and 311527.0 only the 20th prompt ID changed, from 1544 to 1591, matching December 27 and 28. The two jobs alone cannot isolate the replay setting. In 311348.0 the first, unscored forward at position 38 matched all 49 corresponding Jinja tensor digests. Repeating that position with the same token and KV slots changed 48 digests, starting with the two outputs of block 0. The first attention digest still matched. The native job preserved no prompt trace.

This functional result covers the specified configuration only. The independent native record is 253777.0. Cross-engine numerical and performance checks remain open.

LLM-Research/Llama-3.2-1B-Instruct

SHA-256

- test_llm.py 4c12e194ea80fff13ba45d69593945917b0b4521526e082832488ba0fe036327
- model.safetensors 1ff795ff6a07e6a68085d206fb84417da2f083f68391c2843cd2b8ac6df8538f
- junit.xml f727bfbd90480a048fe4b6de48950667e47f09c64109c496a377c7c7aa6704c2
- receipt.json 45901163c2ad8a8ce247ad6a3413afa5be25da8ec48bb4b46ced76a83b8c6291
- worker-evidence.json f5a1fae1a9a805cfefb79194c5558aa358bf5282ee85fd91b9443afca74a75f7
- input-trace.jsonl c5160abc18d660bad21ba35e201349abf279c2834c596fe056b548bf33869843
- response-trace.jsonl 09c2a47e9c6d13724fd30ef2b116fe101f1a77b5cb238a3a69a15732a1481fdb
- prefix.jsonl b5d4e8defcad018e8502807b07f1272206a12c63586174b225352a16294339ec

## CUDA v2 template consistency

[Both runs](llama32-pair-311527.json) used one RTX 4090 each. Native 253777.0 used PyTorch 2.8 and vLLM 0.11 on qh04 with a sampled peak of 22,560 MiB. The historical file placed two imports and logger setup at module scope. Both relevant function ASTs matched the pin. Each independent JUnit passed the second-turn equality assertion within its own engine. Both templates on 311527.0 greeted the user and then acknowledged the absence of visual access for the text-only input. Count this profile once using existing L1. Native prompt and response traces are unavailable for cross-engine text comparison. The test requires no floating-point comparison, training or performance measurement. No model L2, L3 or L4 credit.
