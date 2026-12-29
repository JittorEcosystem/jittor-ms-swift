# Qwen2-0.5B template training and merged inference

`tests/train/test_sft.py::test_template` · `ff512877` · one RTX 4090 per step

[Official runs and historical comparisons](a-sft-originals-20261208.md) cover L1 and L3. PyTorch 234571.0 and Jittor 246614.0 passed the original pytest, completed 75 steps over three epochs, saved 15 checkpoints and ran merged inference. The test has no resume or performance assertion. L4 does not apply.

## L2 comparison

On cscg-qh04, native 282953.0 and candidate 318346.0 (1,142 seconds) captured the first accumulation window. The candidate kept the biased forward projection, used explicit matrix multiplication for the frozen Q input gradient and added the K, V and Q contributions in that order. The four microbatches matched in sampling order, inputs, labels and masks. All 336 initial tensors matched exactly. The 168 dropout modules had matching settings. Both CUDA generators used seed 42 with decoded offsets 0, 672, 1344, 2016 and 2688. Both loss denominators were 233.

Step 318391.0 (456 seconds) reused the candidate gradients for clipping and one fused AdamW update with the original settings. The native arrays came from 307078.0. Both ran on cscg-qh04. All values were finite and within absolute and relative tolerances of 0.01. Zero positions matched throughout and the candidate had zero backend fallbacks.

| Comparison | Maximum absolute difference |
|---|---:|
| Four microbatch losses | 1.19210e-7 |
| 336 accumulated gradients | 1.22071e-4 |
| 336 updated parameters | 2.91039e-11 |
| 336 first moments | 1.55485e-6 |
| 336 second moments | 1.76615e-8 |

Thirteen K/V gradients had rounding differences. The training comparison covers the first update only. Independently trained checkpoints differed, so full 75-step numerical identity remains unestablished. For frozen inference, 278277.0 loaded the same step-75 merged weights on the same GPU at cscg-qh04. All 151,936 last-position scores matched for the 21-token input.

## SHA-256

- 282953.0 · `c52d1fc405eb4f2b321f8ced6202bc307b7a302a8f2c128d386e0b774c05ff35`
- 318346.0 · `36e1b6df72a4568e0895c36477fc071d90a820273933251eaf05f224eab31810`
- 307078.0 · `74f907fd29060025973384fd9b88ce95f8e95d01c34281cb79ad8ea62d3bb3dc`
- 318391.0 · `44a0cb93dd994e203172b155ec80f602a38e6256ae2731a3e798eef88e528cb7`
- 278277.0 · `030314e6b54709d5dc2682e5ffabb82ba2d0c105215937a3a4ea16db0f7d5174`
