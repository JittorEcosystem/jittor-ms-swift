# InternLM2.5-1.8B-Chat inference with both templates

`tests/test_align/test_template/test_llm.py::test_internlm2` used the original `Shanghai_AI_Laboratory/internlm2_5-1_8b-chat`. PyTorch 249293.0 was reused. Jittor 274141.0 passed on one RTX 4090. Both Steps completed with exit 0:0, one JUnit pass each and no skips. The Jittor fallback counter stayed at zero and the Swift source digests matched before and after execution.

The pytest plugin supplied the script entry point imports and resolved the same model ID to 15 shared files verified by size and SHA256. Default and Jinja each completed two turns with seed 42, temperature 0 and the original 128-token limit. The original has no response equality, training or performance assertions. Full acceptance covers CUDA L1 functionality only. L2 through L4 remain unchanged. Other Steps in the batch are evaluated separately. See the [device and receipt record](e-astra3-internlm2-20261217.json).

The historical Native file placed imports differently. The test and inference helper have matching syntax trees. Step 274001.0 failed during tokenizer conversion. In 274096.0 the dynamic cache returned −1 and the model trimmed a 103-position mask to 102. The passing profile used the Native versions of SentencePiece 0.2.0 and Transformers 4.48.3, which returns None for an unbounded dynamic cache.
