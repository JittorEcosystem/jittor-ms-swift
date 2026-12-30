# Keye-VL 1.5 视频投影 / Video projection

`ff512877` · `tests/test_align/test_template/test_video.py::test_keye_vl_1_5`

290335.0 在 cscg-qh04 使用单张 RTX 4090，用时 4 秒。固定第 0 帧归一化输出、权重及偏置，工作区为 1 MiB，两版 cuBLASLt 均选择算法 21 和六路 split-K。12.2.5 复现 290185.0 的首个投影，相对原生有 652798 个值不同。13.1.0 与原生逐值一致。

290390.0 在 cscg-qh04 使用单张 RTX 4090，用时 524 秒。在 Jittor acb79ca50 上复用已核对的编码器输出，两个线性层通过独立的 cuBLASLt 13.1.0 诊断库读取 Jittor 设备指针。19 帧共调用 38 次，78 处张量的类型、形状和摘要均与原生 287317.0 相同，最终视频张量为 2456 × 4096，框架回退计数为零。该库仅用于受控回放，完整生成及 L2 仍待验证。

Step 290335.0 used one RTX 4090 on cscg-qh04 for 4 seconds. With identical frame-zero normalized inputs, weights, bias and a 1 MiB workspace, both cuBLASLt versions selected algorithm 21 with six split-K partitions. Version 12.2.5 reproduced the first projection from 290185.0 with 652,798 values differing from native. Version 13.1.0 matched native exactly.

Step 290390.0 used one RTX 4090 on cscg-qh04 for 524 seconds. The replay reused verified encoder output on Jittor acb79ca50. Both linear layers used an isolated cuBLASLt 13.1.0 diagnostic library with Jittor device pointers. Across 38 calls on 19 frames, all 78 observed tensor types, shapes and digests matched native step 287317.0, including the final 2456 × 4096 video tensor. The framework recorded zero fallbacks. This controlled replay leaves full generation and L2 open.

- 290335.0 lt12.log SHA-256 `efd8db70d92e7f2eeadbc588066d38e72e0a42714bb3c821d3725c37142a4395`
- 290335.0 lt13.log SHA-256 `31b60fd351f50ae45b386096e526ef377062425a90188cb5b341155351ff99ba`
- 287317.0 report.json SHA-256 `bf69a61ff862dfff4c2d08c5286a76d578751aff2c8695f959bda50b09fc2260`
- 290390.0 report.json SHA-256 `44e62e625d0e980b6f0195142add3a87df8733e12e9ba8228f7b5f2f0b70140f`
- 290390.0 candidate.log SHA-256 `52d69c225a2aa2294e8304b485ba300b5e4aa185d8abbcae2301d178095d7cad`

## 从像素到视频嵌入 / From pixels to video embeddings

292315.0 在 cscg-qh06 物理卡 0 使用一张 RTX 4090，用时 1312 秒。从原视频像素开始连续执行视觉塔，保留独立的 cuBLASLt 13.1.0 投影库。输入嵌入、27 层编码器、末端归一化、19 帧各 4 处投影及最终视频嵌入共 106 处均匹配分段归档，框架零回退。最终 2456 × 4096 个值与原生 287317.0 逐值一致。双卡整模型探针 291980.0 的 76 处投影均与本次不同，每帧在 pre_norm 输出处已存在差异。完整生成仍待验证。

Step 292315.0 used one RTX 4090 on cscg-qh06, GPU 0, for 1,312 seconds. The vision tower ran continuously from the video pixels with the isolated cuBLASLt 13.1.0 projector. All 106 observations matched the segment archives, covering the embedding, 27 encoder layers, final normalization, four projection stages for each of 19 frames and the video output. The backend recorded zero fallbacks. All 2456 × 4096 output values matched native step 287317.0 exactly. The two-GPU full-model probe 291980.0 differed at all 76 projection stages, including the pre_norm output of every frame. Full generation remains open.

- 292315.0 report.json SHA-256 `5bdc8f632f59263c2ccefba325cf9a55ace9ed0e362ba746fe2aa9298bc8e4ed`
