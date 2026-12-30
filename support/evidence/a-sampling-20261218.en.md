# Llama 3.1 8B · test_sampling · CUDA L1

`tests/train/test_sample.py::test_sampling` · MS-Swift 4.5.2 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA256 `52b654890c598d09a7e516426b45800f7156e32f17fbf9373cf02e21fd2d5bba`

`LLM-Research/Meta-Llama-3.1-8B-Instruct` · `359efdbb8af05b788a4ad4185215c6b8caa9052c` · `AI-ModelScope/alpaca-gpt4-data-zh#5` · `30822d2`

The original test used the Transformers sampler with five return sequences. Both runs verified all 15 model files and the Chinese dataset, used one RTX 4090 on qh04 with Transformers 4.56.2, completed sampling indices 0 through 4 and wrote a JSONL file. Test code and assertions were unchanged.

| Step | Runtime | JUnit seconds | JUnit SHA256 | JSONL SHA256 |
|---|---|---:|---|---|
| 275601.0 | PyTorch 2.11.0+cu130 | 99.614 | `e4aae9fd227dbed973265db91dfd0b51e7a9a6c092609c7075b50a44368510ac` | `e8f1c3137130da36594846fed870660e91991a54ef97da9f97bfcf5b3fa1990b` |
| 275669.0 | [Jittor](https://github.com/King-Wood-Shen/jittor/commit/0fd619188d0beb30150695b7826ea88a9d10ecbf) | 320.179 | `fe157cf089c9e1a0cbc7a5c50b9c1d0b1ff5ef23201aebb32d47fdf20d4ba2d4` | `0fb9dfad1ab16991720f32553e62d090ea174e6d2f04d25f9e97d5a811feacd1` |

Each sampling process returned 0 and reported one pass with no skips, failures or errors. The candidate runner collected only this node, passed setup, call and teardown, recorded no backend fallbacks and verified unchanged hashes for 532 Swift source files. Native Step 275601.0 succeeded. The combined candidate Step 275669.0 exited 1 after the preceding, separate test_llama3 process timed out at 1,050 seconds. The sampling process ran in its own working directory with separate reports. This entry covers sampling only. The output hashes differ. Numerical parity, output quality and performance remain unverified.

## Independent CUDA sampling

PyTorch 280953.0 (cscg-qh04 GPU 7, 292 seconds) and [Jittor 3bf2e26a1](https://github.com/King-Wood-Shen/jittor/commit/3bf2e26a18699167b98eac8971ea9876dcaf0451) 280963.0 (cscg-qh06 GPU 1, 00:32:32) each used one RTX 4090. Both invoked the same Swift sampling entry point with the original arguments and Transformers 4.56.2. CUDA seed 42 was set once before the first generation call. All 291 parameters and the rotary buffer matched. Each of five prompts generated five sequential responses at temperature 1.0, top-k 50 and top-p 0.9.

All 25 sequences ended at ID 128009. The input, attention mask, position and cache-position digests matched at every step. All 3,986 generated IDs and all 511,228,416 finite BF16 scores matched, verified by per-step SHA-256 over FP32 conversions. Both tolerances were 0.01. The 25-line JSONL files matched and Jittor reported zero fallbacks. Full acceptance combines the earlier L1 with this paired CUDA L2. Sampling has no backward, training, recovery or performance requirement.

SHA-256 (JSONL) `cf5814fc806a051406e69dee02b0ba90a04760a4c9873949452076831d0061e2`

SHA-256 (PyTorch / Jittor JSON) `a6178e7c9de8bcc02a47a98a87b23e56b7d634422cd9fd8034d32c65c3207d7e` / `b47ecc0be2640dbb4c2a8880b9a35efabd11533f002b9c91d257c3022ae74a49`
