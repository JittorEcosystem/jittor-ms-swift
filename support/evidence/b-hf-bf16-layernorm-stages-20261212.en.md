# InternVL3.5-HF BF16 LayerNorm repeatability repair

The fixed ff512877 official node `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` remains unaccepted. Step259210.1 retains the original image,BF16,configuration,128-token limit and SDK/HF text-equality assertion: one failure,zero errors/skips and zero fallbacks. Official-level and complete-node counts do not increase.

Independent fixed-input controls259125 isolate repeat instability to two LayerNorms; attention and MLP are repeatable. Step259180.1 reproduces module/functional variation on the same5×1025×1024 BF16 input,original gamma/beta and eps1e-6. The existing CUDA opt-in is bitwise repeatable across four calls for both norms and meets the original.01/.01 tolerance. Actual input/parameter values and placement remain unchanged after every call.

Only CUDA BF16 no-gradient functional LayerNorm opts into the existing inference kernel. FP16/FP32 retain their original selector without kwargs; training,other devices and kernel arithmetic remain unchanged.

| Stage | Actual Step | Result and boundary |
|---|---|---|
| Public core regression | 259199.1 | Six BF16 specifications,four calls each,including warp/block layouts and the actual5125×1024 shape,pass against independent NumPy float64 on actual rounded BF16 operands; no failures/errors/skips. |
| Two actual LayerNorms | 259199.2 | All six module,functional and explicit-CUDA routes repeat bitwise and meet original tolerance; input/parameters unchanged. |
| Actual vision layer0 | 259199.4 | Full repeats and manual decomposition match bitwise. Four elements still exceed.01/.01 versus Native,max error.03125; numerical acceptance fails. |
| Official original | 259210.1 | Original final text equality still fails; no complete acceptance. |

After the component stages,job259199 exits on invalid generated export names before launching the original. Offline identifier validation fixes the entry;259210 retries only that missing original stage. The inherited production_source_modified=False field in raw receipt259199.2 is inaccurate: its controller makes no dynamic source changes,but the candidate source is the repaired145afbb tree. Raw evidence is preserved with this explicit erratum.

Private tree145afbb/C617 is not a certified default installation. All164 files/330169490bytes across the three archives were SHA256-verified; raw artifacts remain outside the repository. Metadata for753 parameters is rechecked; actual-value bridge258387.4 is reused. See [structured evidence](b-hf-bf16-layernorm-stages-20261212.json).
