# BF16 LayerNorm stage boundary

Public Norm and actual block11 pass; whole-model L2 and default installation remain open. See [evidence](../support/evidence/b-hf-bf16-welford-stages-20261212.en.md).

Follow-up full24-layer vision step259581.1 still fails numerics: the original-pixel branch has2515017 elements outside tolerance,max52.75; the fixed-Native-embedding encoder branch has2411312 outside,max48.25. All436 actual weights match and both branches repeat bitwise. The local repair has not resolved full-encoder deviation and earns no whole-model numerical pass.
