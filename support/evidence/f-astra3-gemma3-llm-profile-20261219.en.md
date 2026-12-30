# gemma-3-1b-it configuration check

`tests/test_align/test_template/test_llm.py::test_gemma3` · [ece4bfbc0](https://github.com/King-Wood-Shen/jittor/commit/ece4bfbc079a8f5e2b2c6b0b827ae1625b115234) · [JSON](f-astra3-gemma3-llm-profile-20261219.json)

Native step 247822.0 and Jittor step 278070.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot. The Jittor run used Transformers 4.56.2. Sampled Jittor memory peaked at 2,446 MiB with zero fallbacks.

Both the default and Jinja templates completed two turns and produced identical second replies under the original assertion. Step 278036.0 observed two mean-square results for identical inputs and weights at layer 23. With `cuda_thread_num=1024` and `use_shared_reduce=2`, step 278043.0 recorded a single hash each for the mean squares and normalized outputs over 32 repetitions. The official test used both compiler options with immediate execution and optional FlashAttention disabled. It took 158.98 seconds with a warm cache.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
