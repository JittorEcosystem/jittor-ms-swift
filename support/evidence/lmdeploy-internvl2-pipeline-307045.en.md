# InternVL2-2B · LMDeploy pipeline · CUDA L2

`tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · `ff512877` · [L1 / Swift L2](g-astra2-internvl2-20261218.en.md) · [JSON](lmdeploy-internvl2-pipeline-307045.json)

| Runtime | Step | Host | GPU | Elapsed | Exit |
|---|---|---|---|---|---|
| PyTorch 2.5.1+cu124 | 307018.0 | cscg-qh04 | 1 × RTX 4090 | 00:00:38 | 0:0 |
| Jittor 2.0.2 | 307045.0 | cscg-qh10 | 1 × RTX 4090 | 00:09:52 | 0:0 |

Both runs called the unchanged `_infer_image_pipeline` with the original prompt, cat.png and a 64-token limit. Each reply matched its archived Swift result (287278.0 / 287339.0). The original pytest runs remain the L1 evidence.

All 171 TurboMind weight entries, visual features, input IDs, generated IDs and 65 × 92,553 scores matched exactly. The candidate reported zero backend fallbacks. This completes the applicable checks for this configuration. The example has no training or performance assertion. The result makes no claim about pipeline speed or default installations.
