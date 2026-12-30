# DeepSeek-VL 1.3B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · `ff512877` · [L1 / Swift L2](g-astra2-deepseek-vl-20261218.en.md) · [JSON](lmdeploy-deepseek_vl-pipeline-307332.json)

| Runtime | Step | Host | GPU | Elapsed | Exit |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307001.0 | cscg-qh04 | 1 × RTX 4090 | 00:00:43 | 0:0 |
| Jittor 2.0.2 | 307332.0 | cscg-qh04 | 1 × RTX 4090 | 00:01:39 | 0:0 |

Both runs called the unchanged `_infer_image_pipeline` with the original prompt, cat.png and a 64-token limit. Each reply matched its archived Swift result (283262.0 / 283669.0). The original pytest runs remain the L1 evidence.

All 171 TurboMind weight entries, visual features, input IDs, generated IDs and 65 × 102,400 scores matched exactly. The candidate reported zero backend fallbacks. This completes the applicable checks for this configuration. The example has no training or performance assertion. The result makes no claim about pipeline speed or default installations.

Candidate 307023.0 timed out while building FlashAttention. The remaining objects were compiled offline against the compute node headers and libraries. Candidate 307332.0 reused native 307001.0 and completed in 99 seconds. All 310 captured vision and alignment state entries, input pixels, projected features and raw vision outputs matched exactly. The time includes setup and is not an inference benchmark.
