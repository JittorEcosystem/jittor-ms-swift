# MiniCPM5-1B inference with both templates

`tests/test_align/test_template/test_llm.py::test_minicpm5` used the original `OpenBMB/MiniCPM5-1B`. PyTorch 247858.0 was reused. Jittor 273882.4 passed on one RTX 4090. Both Steps completed with exit 0:0, one JUnit pass each and no skips. The Jittor fallback counter stayed at zero and the Swift source digests matched before and after execution.

The pytest plugin supplied the script entry point imports and resolved the same model ID to eleven shared files verified by size and SHA256. Default and Jinja each completed two turns with seed 42, temperature 0 and the original 128-token limit. Each backend passed the original second-turn response equality assertion. The test has no training or performance requirements. Full acceptance covers CUDA L1 functionality only. L2 through L4 remain unchanged. Other Steps in the batch are evaluated separately. See the [device and receipt record](e-astra3-minicpm5-20261217.json).
