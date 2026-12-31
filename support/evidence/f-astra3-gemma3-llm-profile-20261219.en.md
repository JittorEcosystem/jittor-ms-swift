# gemma-3-1b-it configuration check

## CUDA v2 · scoped template acceptance

Native 247822.0 and candidate 278070.0 each passed pytest on one RTX 4090 on qh04. The 11-file model manifest and source hashes matched. In 306559.0 the four original messages matched across backends, with prompt lengths of 16, 45, 16 and 45 tokens. Both greeted the user and asked for a description because no image was attached. Each backend satisfied the original Swift versus Jinja second-turn equality assertion. Candidate replies matched the 278070.0 log with zero fallbacks.

Separate score run 306559.0 still failed. Second-turn wording differed across backends, with the first differing continuation input at forward 39. Two rotary frequency buffers differed. The collector checked each array for finiteness. The raw candidate arrays were not retained. The test has no training, recovery or performance requirement. This adds functional credit only, with no numerical L2 pass.

## Earlier records

`tests/test_align/test_template/test_llm.py::test_gemma3` · [ece4bfbc0](https://github.com/King-Wood-Shen/jittor/commit/ece4bfbc079a8f5e2b2c6b0b827ae1625b115234) · [JSON](f-astra3-gemma3-llm-profile-20261219.json)

Native step 247822.0 and Jittor step 278070.0 passed the original ff512877 test on one RTX 4090 each. Both used the same model snapshot. The Jittor run used Transformers 4.56.2. Sampled Jittor memory peaked at 2,446 MiB with zero fallbacks.

Both the default and Jinja templates completed two turns and produced identical second replies under the original assertion. Step 278036.0 observed two mean-square results for identical inputs and weights at layer 23. With `cuda_thread_num=1024` and `use_shared_reduce=2`, step 278043.0 recorded a single hash each for the mean squares and normalized outputs over 32 repetitions. The official test used both compiler options with immediate execution and optional FlashAttention disabled. It took 158.98 seconds with a warm cache.

This functional check leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.
