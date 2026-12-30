# Qwen2-7B LMDeploy server test · CUDA L1/L2

MS-Swift 4.5.2 at `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` ran `tests/deploy/test_logprobs.py::test_lmdeploy` with source SHA256 `83bdb395a9dfe64b6cd4c54beb1c12bb5896f3d4a9541d235e25f22a5acf4c93`. Both sides used `Qwen/Qwen2-7B-Instruct` revision `39693e977abe9d530648468641ad032a02ba93f7` with the original requests, configuration, model and assertions. LMDeploy 0.7.1 TurboMind used `TM_GEMM_TUNE=seq=512` to limit startup GEMM tuning only.

Each side used one RTX 4090 and reported one pass with zero failures, errors or skips. Native PyTorch 2.5.1+cu124 with Transformers 4.48.3 ran on qh06 in Step `275353.0` for 24.265 seconds, JUnit SHA256 `631b8fdaacdbfe937a64cf62bb26e72d862fd06491d9f8ffad980dc13861f912`. Jittor 2.0.2 with Transformers 4.56.2 ran on qh04 in Step `275429.0` for 74.566 seconds, JUnit SHA256 `c1c09549301ccd1fc01cf161b82745510065eb960aeb4789b66f8fe26bf050be`, runner receipt SHA256 `e5da51af836700be396bc9e41e21466db31096666ccb5aa03b4e22df29dc6743`. All 532 candidate source hashes matched before and after execution. Fallback counts were zero in the parent before and after the run and at child startup. The child exit count was unavailable. Both sides warned about semaphore cleanup on exit.

The candidate used DLPack from a [separate Jittor commit](https://github.com/King-Wood-Shen/jittor/commit/abe87ad57de70a886478fa296aa977fed9624922). In Step `275394.0`, each side passed three DLPack checks but the original case crashed after weight conversion. Step `275410.0` located the crash in C++ regex destruction during GPU identification. The passing child used `RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND` only while importing the original `_turbomind` extension, then restored the loader flags.

Both sides returned HTTP 200 for model discovery and both `123*234=?` calls. Regular and streaming requests together used 54 prompt tokens and generated 42 tokens per side, with printed logprobs. The regular replies both gave the incorrect product 28622. The test has no arithmetic assertion. This records service functionality for this configuration only. Full-vocabulary parity, performance, full acceptance and default installation remain unverified.

**Runtime source audit.** The private recipe and runner receipt use `abe87ad57` to identify the DLPack change. The build archive also includes clipping and operator registration changes from `ae4c71c1a` and `1514f4c1a`. Git blob verification matched all 3,475 tracked files to the [combined runtime commit a43b2fa77](https://github.com/King-Wood-Shen/jittor/commit/a43b2fa778116d73faf320bf04dcb5dce25c6756), reconstructed from the sources after the run. The original receipt, Step and counts are unchanged.

## Token-level review

We reused the regular and streaming responses from `275353.0` and `275429.0`. Concatenating the eight logprob chunks of each stream in order yielded 21 tokens including the end marker, matching both regular responses. All four sequences agreed on text, UTF-8 bytes, selected-token logprobs and returned candidate lists.

The requests set `top_logprobs=5`. Each position returned only the selected token with logprob zero. The returned fields cannot establish five-candidate distribution parity. All four responses gave 28622. The correct product is 28782. This stage established L1.

All four token sequences have the same SHA-256 after compact JSON serialization with sorted keys, `3f8e51ff36434b0273382de30ab413603bc27b55af5dbb32a641155c7c6aef2e`.

## Supplementary generation scores

Native Step `282778.0` and Jittor Step `282816.0` each used one RTX 4090 on qh04. Slurm step times of 35 and 541 seconds include setup. Both used the original client and the same model revision. The observer enabled `output_logits='generation'` on a copy of the TurboMind generation configuration. Requests, sampling settings and assertions were unchanged. This probe did not rerun the official pytest case.

Both requests had 27 prompt tokens and identical sequences of 21 generated token IDs across runtimes. Each request produced 21 × 152064 vocabulary scores. Across regular and streaming requests, all 6,386,688 FP32 values matched exactly with identical zero positions. All four arrays had SHA-256 `cce0a5030beea3aa6347f0b98cae3dced81315c9f23d2a0329f64f47b690520e`. The candidate parent, child startup and both capture points reported zero fallbacks. Both runtimes warned about semaphore cleanup on exit.

The supplementary runs recorded `top_k=20` at the TurboMind interface. The original HTTP replies establish that each position returned one candidate. The original runs did not directly record internal `top_k`. This comparison covers the vocabulary scores for these fixed requests only. At this stage, loaded weights and performance were still unverified. Comparison SHA-256 is `c03e0a626e180f10ef5b7d515965fcb3f3f798d3a4bccfe02c604388f66b3025`.

## Loaded parameters and CUDA L2 for the fixed configuration

The initial candidate Step `282892.0` matched all 255 value hashes but retained an extra leading singleton axis on 28 QKV biases. Step `283013.0` reproduced the unchanged view shape after `squeeze_()`. Each used one RTX 4090. The loading check used the [Jittor fix](https://github.com/King-Wood-Shen/jittor/commit/3d40a89d79fadd223541d183e1ec9f1bc5b1519c) after two CUDA view and gradient tests passed in the same step. The original test and vocabulary evidence retain the earlier revisions and were not rerun with this change.

Native Step `282887.0` (qh04, 56 seconds) and candidate Step `283037.0` (cscg-qh04, 00:09:16) used one RTX 4090 each. Both used the model snapshot and TurboMind conversion above. The observer checked each input tensor after the actual `copy_from` call and stopped after conversion without generating another response. The names, shapes, dtypes and complete chunked FP32 value hashes matched for all 255 BF16 weights and biases. No load entries remained. The 7,615,716,864 elements include 28 zero output projection biases of length 3584. The check covers the loading interface. It does not inspect subsequent internal engine layouts.

Independent verification of the vocabulary arrays confirmed matching prompt token hashes and 21 distinct, nonconstant rows per request. The argmax matched the generated token ID at all 42 positions. The original L1 runs and the paired numerical evidence establish L2 and complete acceptance for this configuration. L3 and L4 do not apply because the case has no training step or performance threshold. Default installation remains unverified.

| Artifact | SHA-256 |
|---|---|
| 282892.0 weights.json | `61b28242be1d28108c4d33c09450bff7f8a0df02719b34797d45e8acfe8a0e4a` |
| 283013.0 repro.json | `439f60be45a5ddf844536b81bbd3cf8054f94d45406cd5b901650f300cafda76` |
| 283037.0 regression.log | `cdeb97e03b2b6b3032150f4601253da28ca83d6abf64a059076d5cbfaa63539b` |
| 282887.0 weights.json | `0e143c3aece73cf38db058529e6b3d36792125c7c864b0ea56eed0eda053662b` |
| 283037.0 weights.json | `432f56f3bc632a5e2fe4b5ac6ccade04e5d3ec2ac13ffe0a81ab7b29637e3273` |
| 283037.0 compare.json | `b7661da5fe8f1535b6ba7bc43a690942459bd1e211b0675c5a89531a420c1183` |
