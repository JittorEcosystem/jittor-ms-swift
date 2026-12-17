# allenai/OLMoE-1B-7B-0924-Instruct template acceptance

`tests/test_align/test_template/test_llm.py::test_olmoe` used the pinned model with 13 verified files. Each backend passed the exact second-turn reply equality assertion for the default and Jinja templates.

Native PyTorch 253859.0 ran on cscg-qh04 with a sampled peak of 13732 MiB. Jittor 274092.0 ran on cscg-qh04 with a sampled peak of 14550 MiB. Each allocation used one RTX 4090. Both JUnit reports record one pass and both jobs and steps completed with exit 0:0. Only the assigned GPU was visible under both candidate visibility settings. The fallback count stayed at zero.

The historical native file moved imports and logger initialization to module scope. Its SHA256 matches the retained receipt and all top-level test and helper syntax trees match ff512877. This covers original functionality only. Separate numerical, training and performance counts remain unchanged. See [devices and file hashes](e-astra2-olmoe-20261217.json).
