# Reward original32768 CUDA validation

The original full export passes on independent Native251902.0 and candidate253822.0, one RTX4090 each, under the recorded private profile. Original32768/256 pressure, all24 layers,144 forwards,531 state keys and four groups of120 quantization arrays are verified; candidate fallback is0.

New-artifact frozen500 quality at254034.0 fails the unchanged budget: Native0.714/candidate0.708, paired95% interval[-0.028,0.016], lower bound below-0.02. Independent real Torch reloads both exports. The older8192-block quality result is separate; no complete-node/default-installation or performance credit is added.

[Reviewed evidence](../support/evidence/d-reward-original32768-functional-quality-20261210.en.md) · [Structured summary](../support/evidence/d-reward-original32768-functional-quality-20261210.json)
