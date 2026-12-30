# Yi-Coder inference with both templates

`tests/test_align/test_template/test_llm.py::test_yi_coder` used the original `01ai/Yi-Coder-1.5B-Chat`. PyTorch 247990.0 was reused. Jittor 273882.0 passed on one RTX 4090. Both Steps completed with exit 0:0, one JUnit pass each and no skips. The Jittor fallback counter stayed at zero and the Swift source digests matched before and after execution.

The pytest plugin supplied the script entry point imports and resolved the same model ID to ten shared files verified by size and SHA256. Default and Jinja each completed two turns with seed 42, temperature 0 and the original 128-token limit. The original has no response equality, training or performance assertions. Full acceptance covers CUDA L1 functionality only. L2 through L4 remain unchanged. Other Steps in the batch are evaluated separately. See the [device and receipt record](e-astra3-yi-coder-20261217.json).
