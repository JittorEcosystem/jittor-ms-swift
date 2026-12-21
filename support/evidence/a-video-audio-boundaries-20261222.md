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
