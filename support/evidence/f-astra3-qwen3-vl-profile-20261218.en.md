# Qwen3-VL-4B-Instruct repaired configuration

`tests/test_align/test_template/test_vision.py::test_qwen3_vl` · [ff3dc6e6b](https://github.com/King-Wood-Shen/jittor/commit/ff3dc6e6bfc2cb4206beaf2e2ad7190ae149e291) · [JSON](f-astra3-qwen3-vl-profile-20261218.json)

Native step 271505.0 (qh09) and Jittor step 276128.0 (qh06) each used one RTX 4090. Each passed the original ff512877 assertion that the default template, Jinja and Hugging Face returned identical replies for the same cat.png. Jittor verified 12 model files, peaked at a sampled 9,148 MiB and recorded zero fallbacks.

Steps 275795.0 and 275936.0 encountered device conflicts when joining position indices. Steps 275897.0 and 276079.0 reproduced the stack and cat allocation issues respectively. Scratch storage now follows the input device. When placement conflicts, native cat delegates to the input-scoped implementation. Step 276128.0 checked both placement directions and cat values before running the original test. This functional result leaves pinned counts unchanged. Cross-backend numerical agreement and performance remain unverified.

[Cross-backend review](qwen3-vl-decode-20261230.json) found that the three calls agreed within each backend. Both Swift and Jinja traces diverged across backends at token 4. Native selected 31619 and Jittor selected 3265. Both 128-token sequences survived a decode and re-encode round trip. Offline reconstruction selected greedy decoding on both sides. The historical logs lack the full scores at that step, so the cause remains open.

## CUDA v2 review

Native 271505.0 on qh09 and candidate 276128.0 on qh06 used one RTX 4090 each. The native Swift checkout was 5562a754. The test and both helper functions matched the ff512877 syntax trees. Full native package identity was not established. All 532 candidate Swift files matched the pin. Both runs passed the equality assertion across default, Jinja and direct HF generation within each backend. The kitten descriptions contained 622 and 601 characters and [differed from token four](qwen3-vl-decode-20261230.json). [Log and JUnit digests](vision-template-pairs-1231.json) support one acceptance for the scoped test. Prior failures remain recorded. No model L2, training or performance credit.
