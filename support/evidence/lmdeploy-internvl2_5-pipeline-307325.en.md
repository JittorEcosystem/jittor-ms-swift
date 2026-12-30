# InternVL2.5-4B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · `ff512877` · [L1 / Swift L2](g-astra2-internvl25-4b-20261219.en.md) · [JSON](lmdeploy-internvl2_5-pipeline-307325.json)

| Runtime | Step | Host | GPU | Elapsed | Exit |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307085.0 | cscg-qh10 | 1 × RTX 4090 | 00:00:46 | 0:0 |
| Jittor 2.0.2 | 307325.0 | cscg-qh04 | 1 × RTX 4090 | 00:01:06 | 0:0 |

Both runs called the unchanged `_infer_image_pipeline` with the original prompt, cat.png and a 64-token limit. Each reply matched its archived Swift result (287279.0 / 287340.0). The original pytest runs remain the L1 evidence.

All 327 TurboMind weight entries, visual features, input IDs, generated IDs and 63 × 151,674 scores matched exactly. The candidate reported zero backend fallbacks. This completes the applicable checks for this configuration. The example has no training or performance assertion. The result makes no claim about pipeline speed or default installations.

The first pipeline candidate (307086.0) retained a leading singleton axis on all 36 QKV biases, as did the archived Swift candidate (287340.0). The isolated LMDeploy 0.7.1 loader now assigns `qkv = qkv.reshape(-1)` in the one-dimensional branch of `merge_qkv_v2`. The repeated candidate matched both native captures exactly, including all 36 BF16 shapes [2560]. All other entries matched the archived candidate unchanged. All 346 vision and projection parameters matched. The original shape mismatch remains recorded.
