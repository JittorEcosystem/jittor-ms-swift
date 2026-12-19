# Qwen2.5-Omni · Text component

`tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`

All nine Qwen2.5-Omni text predictions matched the native logits exactly. The image request and official L2 remain open.

PyTorch `258540.1` · qh10 · 1 × RTX 4090

Jittor `280465.0` · qh04 · 1 × RTX 4090

9 × 152,064 · atol = rtol = 0.01 · [SHA-256](b-astra2-omni-text-20261220.json)

The Jittor CUDA diagnostic reconstructed request 0 from the original 20 token IDs and verified each text weight against the archived parameter hashes. It used the cached attention keys and values, selected tokens greedily and compared the nine vectors after generation. FlashAttention recorded 252 hits with zero misses. No backend fallback occurred. Peak sampled usage was 15,092 MiB.

In the separate layer replay, 280448.0 reproduced the native first vector. The decomposed RMSNorm in 280439.0 first changed the block output at index 12. Step 280460.0 localized the first BF16 discrepancy to the normalization after attention. The existing fused kernel in 280462.0 restored the first vector. This experiment does not establish the cause of every discrepancy in the older integrated build.

The test file was not rerun. The original comparison on 258540.1 and 258540.3 remains failed with 307,475 text and 2,175,002 image-request values outside tolerance per template. This component result leaves the official L1 status and all acceptance counts unchanged.
