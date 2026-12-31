# DeepSeek-R1-Distill-Qwen-7B · test_tool.py · CUDA L1

## CUDA v2 · reply to a supplied weather result

Acceptance covers the Jinja adaptation only. The input specifies get_current_weather, Beijing and Celsius, then supplies a successful result. Both replies reported 25°C and partly cloudy conditions in Beijing. The test requires no autonomous tool selection, external execution, training, recovery or performance target.

Both original pytest runs passed. The subsequent [FlashAttention score check](r1-tool-l2-317722.en.md) reused the same native reference and matched 340 state entries, 105 prompt IDs, 38 generated IDs and 5,778,432 finite scores. The initial candidate score failure below still stands. The default configuration with the missing mapping remains unsuccessful.

## Earlier runs

`tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · [ff512877](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_tool.py#L62) · [9cdfcf6](https://github.com/JittorEcosystem/jittor-ms-swift/tree/9cdfcf6e12d9b15ef8aa436e3bd7d9546c66c1c6/tools/unit_cuda_mac2/r1_tool) · [JSON](a-r1-tool-profile-313336.json)
Native 313335.0 took 50 seconds and Jittor 313336.0 took 13 minutes 59 seconds. Both ran on the same RTX 4090 on qh08 at different times. Each exited 0:0 with one JUnit pass and no skips. The candidate recorded zero fallback.

The official test supplies the weather call and result and has no reply assertion. Steps 278829.0 and 278830.0 failed because Swift lacked the deepseek_r1 tool mapping. Both runs used Transformers 4.56.2 and the original tokenizer Jinja template from revision 5b24680. Both passed the original messages and tool definitions. This template does not separately serialize tool definitions. All 105 input IDs matched direct tokenizer rendering. Temperature remained zero with a 512-token limit. Both replies reported Beijing at 25°C with partly cloudy skies. This covers a supplied tool result only. Tool selection and invocation were not tested.

All 340 state entries matched. Both generated 38 tokens and diverged at token 3. At the three matched prefixes, 385,930 of 456,192 scores exceeded absolute and relative tolerances of 0.01. The largest absolute difference was 0.4609375. Functional credit is limited to the repaired profile. L2 failed and pinned acceptance remains open.
