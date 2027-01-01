# Resource controls for three text template tests

Each original model requires more than 24 GiB for weights alone. For each test, both backends used the same substitute configuration. Each step ran on one RTX 4090 with BF16 parameters on CUDA. Each of the six JUnit reports records one pass. All three Jittor runs recorded zero backend fallbacks. Paths below are relative to `tests/test_align/test_template/`.

| Test | Original model → substitute weights | PyTorch step | Jittor step | Comparison |
|---|---|---|---|---|
| `test_agent.py::test_qwen3_5` | Qwen3.5-35B-A3B → Qwen3.5-0.8B | 326872.0 | 327046.0 | Both requested Beijing in Fahrenheit and returned identical replies reporting sunny weather at 32°F. |
| `test_agent.py::test_qwen3_coder` | Qwen3-Coder-30B-A3B-Instruct → Qwen3.5-0.8B | 327654.0 | 327676.0 | Both kept the qwen3_coder template, requested Beijing in Celsius and reported sunny weather at 32°C. Jittor also reported the 50% humidity supplied by the tool. |
| `test_llm.py::test_kimi_dev` | Kimi-Dev-72B → Qwen2.5-1.5B-Instruct | 327186.0 | 327217.0 | Both turns matched across backends and templates using qwen2_5. The second turn contained a text placeholder with no image attached. |

Both agent tests produced a weather tool call and passed the Swift and Jinja input ID equality assertion for dataset row 7. The two inference prompts contained 354 and 461 tokens for Qwen3.5 and 427 and 535 for Coder. Corresponding input IDs matched across backends. The tool returned fixed synthetic data. The original assertions do not require identical final wording.

These controls cover the specified template paths only. They do not establish original expert routing, weight coverage or numerical equivalence. All three original tests remain open and the official count is unchanged. [Sanitized evidence](template-controls-327676.json)
