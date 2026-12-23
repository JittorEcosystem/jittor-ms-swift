# mistralai/Ministral-3-8B-Reasoning-2512 · configured CUDA L1

`tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` · SHA-256 `dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0`

ModelScope `mistralai/Ministral-3-8B-Reasoning-2512` · `4179ed6cfd6bf1a91c40345e248b4c4678fcac93` · Transformers 5.7.0

| Step | CUDA | JUnit (s) | JUnit SHA-256 |
|---|---|---:|---|
| PyTorch 2.13.0+cu130 · `278996.0` | cscg-qh04 · 1 × RTX 4090 | 19.497 | `f3a09eb95f24171c07dcfcb1f958c90b6514cfad844d1d4a109878114780d692` |
| [Jittor 2.0.2](https://github.com/King-Wood-Shen/jittor/commit/a4d20e297f3d92814ee719243273706f8b8ddfa4) · `279927.0` | cscg-qh04 · 1 × RTX 4090 | 157.496 | `8e42a6a52fb8947e3c986980f33cb9a9d2ca285bda515bd880b7c509a716f9e5` |

Each run passed one test with no failures, errors or skips. Each Step verified 18 files and matched the transfer receipt to its own job. Pytest setup supplied names imported at script entry. The test file digest stayed unchanged. Each run passed the original equality assertion on the first 256 characters of the Swift and Jinja replies.Candidate step 279847.0 diverged at generated token 21 on identical inputs. This run used CUDA_LAUNCH_BLOCKING=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8 with synchronous projection readbacks. Both paths generated 128 tokens. At step 21, tokens 1046 and 1321 tied at 22.625. Asynchronous stability remains unverified. The original cat.png digest was verified. The candidate converted grouping dimensions to tuples and checked 3,136 image positions. All 531 parameter tensors were on cuda:0 before inference.

The candidate used an issubclass check in a private Transformers copy, cuBLAS 12.4.5.8 and cuDNN 9.19.0.56. The Jittor backend fallback counter was zero. Full reply digests differed across runs. Layer-level numerical parity, quality and default installation remain unverified. See the [run record](b-astra2-ministral-reasoning-20261220.json).

## First generated token difference at step 56

The archived native run `281257.0` and synchronized candidate run `279927.0` each used one RTX 4090. The 942 input IDs and first 55 generated IDs matched across runtimes for both Swift and Jinja. At step 21, tokens 1046 and 1321 tied at 22.625 and both runtimes selected 1046. At step 56, native scores for 29025 and 3435 were 15.75 and 15.6875. The candidate reversed their order with scores of 15.6875 and 15.75. The candidate retained only the two highest scores and a full vocabulary digest per step. These records cannot establish full vocabulary L2 parity. [JSON](b-astra2-ministral-first-difference-20261221.json)

Candidate `284606.0` passed the original assertions on one RTX 4090 with zero backend fallbacks. Against native `281257.0`, both templates again diverged at step 56. Each comparison covers 7,340,032 scores across the first 56 steps with identical context. With absolute and relative tolerances of 0.01, 1,446,678 Swift scores and 1,527,477 Jinja scores exceeded tolerance. Both maximum absolute errors were 0.46875. L1 stands. L2 failed. [JSON](b-astra2-ministral-paired-20261221.json)

Candidate `291345.0` used CUTLASS vision attention, FP32 patch convolution and custom RMS reductions on one RTX 4090. It passed the original assertions with zero backend fallbacks. Both templates first diverged from native `281257.0` at token 56. Across 7,340,032 scores per template with matching context, 1,267,261 Swift scores and 1,170,389 Jinja scores exceeded tolerance. Maximum absolute error was 0.1875 for both. The two candidate templates had identical inputs and identical first-step scores. At step two, 117,046 scores differed between them. L1 stands. L2 failed. [JSON](b-astra2-ministral-vision-20261223.json)

Candidate `291552.0` passed the original assertions on one RTX 4090 with zero backend fallbacks. All 8,704 language attention calls used FlashAttention. Swift and Jinja produced identical scores across all 128 steps. Against native `281257.0`, 940,055 of 7,340,032 scores per template exceeded tolerance over the first 56 steps with matching context. Maximum absolute error was 0.15625. At step 56 the candidate scored both tokens 29025 and 3435 at 15.6875 and selected 3435. Native scored 29025 at 15.75 and selected it. L2 failed. [JSON](b-astra2-ministral-flash-20261223.json)

Candidate `291835.0` used separate YaRN products and FlashAttention. Swift and Jinja each matched native `281257.0` exactly for the first eight score vectors. Differences exceeded tolerance from step 9. Through step 56, 547,935 scores per template exceeded tolerance, with a maximum absolute error of 0.21875. At step 56 native selected 29025 and the candidate selected 3435. The original assertions passed with zero backend fallbacks. L2 failed. [JSON](b-astra2-ministral-decode-20261223.json)

Candidate `292547.0` passed [configured CUDA L2](b-astra2-ministral-reasoning-l2-20261223.en.md) with exact full-vocabulary scores.
