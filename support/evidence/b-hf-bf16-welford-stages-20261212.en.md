# InternVL3.5-HF BF16 LayerNorm arithmetic alignment and vision-block regression

This record accepts only the specified components and actual vision block. Consistency-only L1 for `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` reuses259309.5. Whole-model numerical L2,complete-node and default-install acceptance remain open; no official-level counts increase.

With each block fixed to its actual Native input,259446.2 identifies index11 as the first independent block outside tolerance: one element,max error.0625. Step259523.1 separates statistics and affine arithmetic on that actual5×1025×1024 BF16 input,original gamma/beta and eps1e-6. The current public path differs at57 elements while remaining within.01/.01. Pinned Native mean/rstd plus explicit FMA affine is bitwise exact. The128-thread vec4 Welford/explicit-FMA variant matches both statistics and all output bits. A two-pass replay exactly reproduces the old public output.

The minimal public-source change applies only to CUDA,no-gradient,BF16 input and BF16 tensor affine,width1024,with arbitrary row count. FP64 extreme-value protection is retained. Other dtypes,widths,scalar affine,backends and training retain their paths. Static AST checks preserve existing kernel functions. Global strict math is unchanged; FMA is explicit only in this entry.

| Stage | Actual Step | Accepted scope |
|---|---|---|
| Public operator regressions | 259567.1 | Five tests,no failures/errors/skips:20 original FP16/FP32 configurations,six BF16 specifications with four repeats each,and three BF16 huge-finite/constant/tiny rows against independent float64 references. |
| Actual public Norm entries | 259567.2 | Four functional and four module calls,all bitwise equal to Native259501.1. |
| Actual Native block controls | 259567.3 | All18 actual weights unchanged; full output reproduces259446.1 bitwise; repeats and manual decomposition are bitwise exact. |
| Full candidate vision block11 | 259567.4 | Zero elements outside original.01/.01,max error.015625; repeats/manual decomposition match bitwise. |
| Fixed actual Native operands | 259567.4 | norm_before,norm_after and MLP are bitwise equal; attention max error.001953125 meets original tolerance. |

Private CUDA declaration-placement failure259501.2 is retained without a numerical verdict. After correction,all seven variants compile offline before candidate-only259523; Native statistics are reused. All170 files/243749828bytes across three archives were individually SHA256-verified.

These are scoped component results on private source snapshot1b2a53b/C617 and Transformers5.13.0,without an installable core release commit or default-dependency certification. Original official inputs,configuration,dtype,generation limits and assertions remain unchanged; passed official L1 is not rerun. The24-layer encoder and whole-model numerics require separate acceptance. See [structured evidence](b-hf-bf16-welford-stages-20261212.json).

Follow-up full24-layer vision step259581.1 still fails numerics: the original-pixel branch has2515017 elements outside tolerance,max52.75; the fixed-Native-embedding encoder branch has2411312 outside,max48.25. All436 actual weights match and both branches repeat bitwise. The local repair has not resolved full-encoder deviation and earns no whole-model numerical pass.
