# InternVL3.5-HF antialias and original-case stages

The fixed ff512877 node `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` remains unaccepted. Step258711.3 preserves the original model, image,128-token limit,dtype,configuration and assertions, and still fails `response == response2`; both original paths produce repetitive text. No official L1/L2/L3/L4 or complete-node count increases.

| Stage | Actual Step / reuse | Result and boundary |
|---|---|---|
| Antialias components | Native258674.1;30 passing candidate outputs reused from258674.2;8 FP64 outputs retested at258711.1 | All30 contracts/38 outputs and gradients pass. Original uint8 image pixels match bitwise; FP64 max error is about1.23e-15 against1e-10. This is component evidence. |
| Original five-patch processor | 258711.2 | FP32 [5,3,448,448] pixels and int64 [1,1297] IDs/mask match Native bitwise, max error0, zero fallbacks; no model execution. |
| Official original | 258711.3 | One test,one failure,zero errors/skips. Original final SDK/HF text assertion remains enforced. |

The actual processor requires antialiased bicubic resizing; the old frontend ignored antialias. The repair preserves uint8 fixed-point per-axis rounding/saturation and floating-point device/gradient behavior. FP64 coefficient constants need explicit float64 construction to prevent default FP32 conversion. Native reference and thirty passing candidate outputs were reused; only eight missing FP64 outputs were retested. Correct preprocessing does not establish correct whole-model numerics.

This job rechecks metadata for753 CUDA/BF16 parameters and reuses actual-value bridge258387.4; values were not rechecked. Treeaf3a4fd1/C617 is a private integration snapshot, not a certified default installation. All57 archive files/3334369bytes were individually SHA256-verified; raw logs/arrays remain outside the repository. See [structured evidence](b-hf-antialias-stages-20261212.json).
