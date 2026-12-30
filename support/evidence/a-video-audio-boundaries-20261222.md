# 视频与音频分段验证 / Video and audio diagnostics

## Keye-VL 1.5

上游 `ff512877` 的 `tests/test_align/test_template/test_video.py::test_keye_vl_1_5` 在 287170.0（cscg-qh10，两张 RTX 4090，2,248 秒）通过原断言。与 280731.0 的原生输出相比，共同的 60 个位置中有 1,684,432 个分数超差，最大绝对差为 0.875，第 60 个词元首次不同。单卡回放复用相同的 9,824 个图块嵌入及 432 份编码器参数。原生 287250.0（cscg-qh04，24 秒）与 Jittor `4351d46a4` 的 287255.0（cscg-qh10，1,144 秒）各使用一张 RTX 4090，27 层 BF16 输出均逐值一致。回放止于最后一个编码器层，未覆盖后续归一化、合并和解码。

The original assertions in upstream `ff512877` passed on step 287170.0 (cscg-qh10, two RTX 4090s, 2,248 seconds). Against native step 280731.0, 1,684,432 scores exceeded tolerance across 60 shared positions. The maximum absolute difference was 0.875 and the first token mismatch was at position 60 (one-based). A replay used identical embeddings for 9,824 patches and 432 encoder parameter tensors. All 27 BF16 layer outputs matched exactly between native step 287250.0 (cscg-qh04, 24 seconds) and Jittor `4351d46a4` step 287255.0 (cscg-qh10, 1,144 seconds), each using one RTX 4090. The replay ended before final normalization, merging and decoding.

## Gemma3n

针对 `tests/test_align/test_template/test_audio.py::test_gemma3n`，287276.0（cscg-qh17，单张 RTX 4090，475 秒）使用已核对的首块卷积输出。原生与 Jittor `8f8dbdf72` 的归一化及 SiLU 输出逐值一致，线性投影有 109,359 个值不同。改用原生 SiLU 输出作为投影输入，差异数量不变。两项回放的候选均无后端回退，均未授予完整 L2。

Step 287276.0 (cscg-qh17, one RTX 4090, 475 seconds) reused the verified first-block convolution output. Normalization and SiLU matched exactly between native and Jittor `8f8dbdf72`. The linear projection differed in 109,359 values, even when fed the native SiLU output. Neither candidate replay used a backend fallback. Both full L2 checks remain open.

- 287170.0 compare315.json SHA-256 `2b232e885b60d47efe02d6adcf6a514c4f22f1b8d5448c3737c2d0545a45825e`
- 287250.0 report.json SHA-256 `274a8fddb088842d400cc90e1bf07714ea93f606df2ab5903d0e00e2c512c02e`
- 287255.0 report.json SHA-256 `34debf0866cc85e358b873c3c31861870ec673b16b8d4935f379f508d4996127`
- 287276.0 candidate.json SHA-256 `d36fd0414f98294aead5ac5f0e2df4715e363a4f42e8b4e1021d85560194356f`

## 首块投影与视频合并 / First-block projection and video merging

Gemma3n 的受控回放仅在卷积模块的末端投影显式使用转置存储的输入。Jittor `8f8dbdf72` 的 287341.0（cscg-qh10，613 秒）与原生 286811.0（cscg-qh04，11 秒）在首个 Conformer 块的 28 处观测均逐值一致。该布局由诊断脚本指定，尚未验证完整音频解码。

The controlled Gemma3n replay used transposed input storage specifically for the convolution module’s final projection. Jittor `8f8dbdf72` step 287341.0 (cscg-qh10, 613 seconds) matched native step 286811.0 (cscg-qh04, 11 seconds) exactly at all 28 observations in the first Conformer block. The diagnostic script selected this layout. Full audio decoding remains unverified.

Keye-VL 1.5 的原生 287317.0（17 秒）和 Jittor `4351d46a4` 的 287350.0（538 秒）在 cscg-qh04 复用同一输入。编码器末端的 `post_layernorm` 一致，从第 0 帧的 `pre_norm` 开始，19 帧共 76 个中间结果和合并视频张量均不一致，候选断言失败。以上四个 Step 各使用一张 RTX 4090，候选均无后端回退。两项完整 L2 仍待验证。

Keye-VL 1.5 native step 287317.0 (17 seconds) and Jittor `4351d46a4` step 287350.0 (538 seconds) used identical inputs on cscg-qh04. The final encoder `post_layernorm` matched. Starting at frame 0’s `pre_norm`, all 76 intermediate results across 19 frames and the merged video tensor differed, failing the candidate assertion. Each of these four steps used one RTX 4090. Neither candidate used a backend fallback. Both full L2 checks remain open.

- 286811.0 report.json SHA-256 `49841a3ac6c1bfdf294096f96cc1c37903db031699d860744a25e350ddf3e65a`
- 287341.0 report.json SHA-256 `ca5600108a9503ccc87a1828febb1a318aeb71ee95a122693cf5a5415801ef4e`
- 287317.0 report.json SHA-256 `bf69a61ff862dfff4c2d08c5286a76d578751aff2c8695f959bda50b09fc2260`
- 287350.0 report.json SHA-256 `88f3ba53d27da2a5174641ebd2ef50d2c606b9723e6b225f4ec75621e6d1859b`

## Keye-VL 1.5 视频合并复测 / Video merger replay

Jittor [acb79ca50](https://github.com/King-Wood-Shen/jittor/commit/acb79ca50a3a99829156cb89c41ae558274b68bc) 将已有的 BF16 仿射 LayerNorm 推理实现扩展至 4,608 维。290185.0 在 cscg-qh04 的一张 RTX 4090 上用时 535 秒，极值回归通过。与 287317.0 相比，编码器末端归一化及全部 19 帧的 `pre_norm` 均逐值一致，无后端回退。第 0 帧的首个线性投影仍有 652,798 个值不同，峰差 0.0625。共 58 处观测未对齐，合并输出断言失败，完整 L2 仍待验收。

Jittor acb79ca50 extended the existing BF16 affine LayerNorm inference implementation to width 4,608. Step 290185.0 ran for 535 seconds on one RTX 4090 on cscg-qh04 and passed the extreme-value regression. The final encoder normalization and all 19 frame `pre_norm` outputs matched 287317.0 exactly with no backend fallback. The first linear projection on frame 0 differed at 652,798 values with a maximum absolute difference of 0.0625. The merger assertion failed with 58 mismatched observations. Full L2 remains open.

- 290185.0 regression.log SHA-256 `1bf4754226c96888844134961a5566c538cd204cd52ee5b20f25e6c8448789f3`
- 290185.0 report.json SHA-256 `f88037154494c7a63a0aef351d5732d3181865d548ec8797059e2b721e873618`
- 290185.0 candidate.log SHA-256 `0bd19a9f50db4ca9607a78030b46773ed5aacbc8a119ef1e7022776d3af2972c`

## Gemma3n 卷积输出布局 / Convolution output layout

`ff512877` · `tests/test_align/test_template/test_audio.py::test_gemma3n`

原生 291324.0 在 cscg-qh04 单张 RTX 4090 上用时 12 秒。复用首块卷积输出和权重，对形状为 1 × 225 × 1536 的输入分别保留转置布局和转为连续布局。两路在裁剪、RMSNorm 和 SiLU 后数值逐值一致，步幅分别保持 [345600, 1, 225] 和 [345600, 1536, 1]。线性投影分别精确复现 287276.0 的原生与候选结果，两路相差 109359 个值。此诊断未验证完整音频生成。

Native step 291324.0 took 12 seconds on one RTX 4090 on cscg-qh04. Using the archived convolution output and weights from the first block, the two inputs of shape 1 × 225 × 1536 retained strides [345600, 1, 225] and [345600, 1536, 1] through clamping, RMSNorm and SiLU with identical values. The projections reproduced the native and candidate outputs from 287276.0 respectively, differing in 109,359 values. Full audio generation remains unverified.

- 291324.0 report.json SHA-256 `6029fad94d5c8305c3579c3e54d1eb64fe8035864c1c245f3f9d9e76a6a5f1d2`

## Gemma3n 首个音频块 / First Gemma3n audio block

[候选代码 / Candidate revision d848774fa](https://github.com/King-Wood-Shen/jittor/commit/d848774fa4a6da0759a79aad3d0577a2d1af963d)

291820.0 在 cscg-qh06 单张 RTX 4090 上运行 666 秒，复用归档输入、掩码及 22 份权重，执行 Transformers 4.57.6 的首个音频 Conformer 块。输入和卷积输出均匹配，SiLU 后步幅为 [345600, 1, 225]。原始线性投影与原生逐值一致，286811.0 的 28 处观测全部匹配，后端回退为零。

291510.0 的两项 CUDA 回归通过。额外构造的转置视图仍有限制。291687.0 中延迟视图匹配，显式同步和底层存储视图各有 109,359 处投影差异。此次未验证完整音频生成。

Step 291820.0 ran the first Transformers 4.57.6 audio Conformer block on one RTX 4090 on cscg-qh06 in 666 seconds using archived inputs, mask and 22 weights. The convolution input and output matched. The SiLU output retained strides [345600, 1, 225]. The original linear projection matched exactly, as did all 28 observations from 286811.0. No backend fallback occurred.

Both CUDA regression tests passed in 291510.0. Separately constructed transpose views still have a limitation. In step 291687.0 the lazy view matched, while the synchronized and direct storage views each differed at 109,359 projection values. Full audio generation remains unverified.

- 291820.0 report.json SHA-256 `b1e9c47cd5eeb8b01944bbb1ac059a98993c05678ff6d41096991fd8327188ac`

## Gemma3n 第二个音频块 / Second Gemma3n audio block

[候选代码 / Candidate revision ee30439e7](https://github.com/King-Wood-Shen/jittor/commit/ee30439e7955db3543e1baae875aa26f612cbd36)

292598.0 在一张 RTX 4090 上通过三项回归，归一化输入、平方、均值及输出与原生 292586.0 逐值一致。292623.0 在 cscg-qh07 的一张 RTX 4090 上运行 689 秒，启用 JITTOR_TORCH_STRIDED_MEAN=1，复用第一块的原生输出，第二块的 28 处观测均匹配 292545.0，后端回退为零。完整音频生成仍待验证。

Step 292598.0 passed three regression tests on one RTX 4090. The normalization inputs, squares, means and outputs matched native step 292586.0 exactly. Step 292623.0 took 689 seconds on one RTX 4090 on cscg-qh07 with JITTOR_TORCH_STRIDED_MEAN=1. Starting from the native output of the first block, all 28 observations in the second block matched 292545.0 with zero backend fallbacks. Full audio generation remains open.

292623.0 · report.json SHA-256 `fafc54d231ab43a0a2d283502a4f30c6a91967002e73e309652bf4d4836c3dcd`
