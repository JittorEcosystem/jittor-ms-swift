# Group B classification alignment: original L1 and scoped training L3

For pinned MS-Swift 4.5.2 `ff512877`, complete original L1 for `tests/test_align/test_cls.py::test_llm` reuses Native `253452.0` and candidate `254195.2`. Three classification configurations and one generative configuration retain four training and eight inference calls. Each trains 112 updates with batch 4, accumulation 4, one epoch, max_length 512 and save_steps 100. Every inference call returns 200 results; the original calculates/prints accuracy without a fixed accuracy assertion.

Complete checkpoint100/112 payloads for configurations 1–3 were retained. Configuration4 optimizer/scheduler payloads were omitted from the old archive; hashes cannot recover them. On one RTX 4090, `255394.2` reruns only the original fourth 112-step configuration from initialization and preserves all payloads. This is neither another complete official pytest nor recovery of the old files. Both adapter hashes differ from their historical counterparts, so both original batch1/16 inference calls actually rerun with200 results each,181/200 and180/200 correct. Job and Step complete0:0; all 73 archived files totaling 107,999,787 bytes pass individual SHA checks.

All 337/337/148/336 trainable tensors change from initialization to final values, and checkpoint112 matches the recorded live final parameters. Across eight checkpoints, all 2,316 saved optimizer-state observations have actual step100/112, finite, changing moments and consistent scheduler steps, counts and learning rates. Original payload SHA values remain unchanged. Configurations1–3 are reused; only the missing fourth stage is supplemented. The bounded NumPy reader imports neither Torch nor Jittor, retains eight boundary checks, and has SHA `cc9cbc5910a25206683ff777159358f905edf26dfe0e8ee268039ce5c05c4019`.

Parameter-tensor changes from 100 to 112 number 337/337/147/336. One BERT BF16 `classifier.bias` retains its late endpoint bits while its counters/moments advance and its initial/final values differ. The original has no requirement that every tensor change bits in every subinterval. A reference update using actual final moments and the original cosine learning rate is about5.2–7.5e-10, below the BF16 half-gap9.54e-7, demonstrating that real updates need not change parameter bits. This does not observe or prove every numerical update101–112. The fact is retained, without changing model dtype, original assertions or tolerance.

Only L3 within the original training/save/checkpoint-inference scope is accepted after combining complete workflow, real updates, numeric saved state, live/saved parameter identity and checkpoint inference. The original has no resume call. Resume execution, RNG restoration and Native Torch file interoperability remain unverified. Native `weights_only` protocol4 FRAME limitations prove neither corruption nor interoperability. Independent numerical/gradient L2 remains open; original L4 is inapplicable and time is scheduling data only. Candidate source is unpublished tree `3305bc2b8ef8102f28b56e3ba0fce49e5db7f8fa` / core `c617485…`, not an installable commit; default installation is uncertified.

Only one scoped L3 is added. Existing L1 is not counted again; complete-node and aggregate_full totals remain unchanged. Historical missing files and private verifier path/F32-only assumption failures are retained. Later comparison widens original BF16 bits losslessly, without editing GPU artifacts. See the [machine receipt](b-cls-alignment-original-l1-20261211.json) and [validation summary](../../docs/validation-b-cls-alignment-l1-20261211.en.md). [中文](b-cls-alignment-original-l1-20261211.md).

## Controlled attention comparison for the first configuration

The Qwen2.5-0.5B-Instruct comparison used the same 337 initial tensors, inputs and random offsets. Candidate 292524.0 differed from default native 292525.0 at 285 first-batch forward observations, starting at the input of the attention output projection in layer 0. Native step 292669.0 restricted all 24 attention calls to cuDNN and took 18 seconds on one RTX 4090. All 290 observations and the loss matched the candidate exactly.

Native step 292676.0 ran four microbatches and one update in 38 seconds on one RTX 4090. Each microbatch made 48 cuDNN attention calls including recomputation. All four losses matched archived candidate 292493.0. The fourth accumulated gradient still differed at 2,395,814 values, including 424 zero-position mismatches. Default backend and full training parity remain open for L2.

- 292525.0 report.json SHA-256 `99cba4a162e27272f699885f36ac24855ea96ffa7e1f14328a0cbbfe6893fc19`
- 292524.0 report.json SHA-256 `660c4f5208f2b8ecc0b0a25ca7c36361126418c18b39bee5e0cdcee4e9eb19fb`
- 292669.0 report.json SHA-256 `52b9762b948bbddf9e12b3cb518046c2850ac29dd9f8bdc7a06a0e5623a0eb6c`
- 292493.0 report.json SHA-256 `475e82ea420a367d877ee263c5cf29f9d91255246438d5b0282500ec757a05f0`
- 292676.0 report.json SHA-256 `ff48e1d2a7a842b8e89396df07dbb64206f5e8d8e8e614aa273b37ca487e9abe`

## Frozen projections during recomputation

Step 294254.0 took 470 seconds on one RTX 4090 (GPU 4, cscg-qh09). Jittor d0fbfc9b6 passed two BF16 frozen projection tests covering input gradients with autocast enabled and disabled. Using the layer 23 input and frozen weights from native step 292851.0, input normalization and the biased Q, K and V projections matched native values exactly with gradients enabled and disabled. All six projections used cuBLASLt with zero backend fallbacks. This local replay did not cover downstream attention or full microbatch gradients. L2 remains open.

- 292851.0 report.json SHA-256 `245720b07feec1ba322b84e2e3dfb628c2d658674852872b7d753e3f7cd5f3e8`
- 294254.0 report.json SHA-256 `cf4f8daf4aa3d9ba3c4d8a2cc84ffb07a1df131941a002578d9fb8d74184c453`
- 294254.0 junit.xml SHA-256 `7baaca180bb3e86c4bc82f8920c3192363d3ef3b4301cf75befca29521c27f42`

## First microbatch recomputation

Step 294478.0 used one RTX 4090 (GPU 6, cscg-qh04) for 962 seconds. Jittor d0fbfc9b6 restored the native initialization and random state with zero backend fallbacks. All 29 final-layer and classifier observations matched 292695.0 exactly. Against the forced cuDNN attention control 292676.0, the first microbatch loss matched exactly. Of 4,400,896 values across 337 gradients, 575,465 differed but all met 0.01 + 0.01 × |native| with matching zero locations. Against the default native run 292440.0, 2,316,851 gradient values differed. Full acceptance remains open.

- 292676.0 report.json SHA-256 `ff48e1d2a7a842b8e89396df07dbb64206f5e8d8e8e614aa273b37ca487e9abe`
- 294478.0 report.json SHA-256 `876ec413c828e1a10dfb4837dddd922a0bd5e4d34857685527e282764a6c6b9c`
- 292695.0 report.json SHA-256 `b745c7e6edb66fae744167f81eceeb6beb0bef4f54e144447666a5d6b07b31dd`

## Controlled first update

Step 294627.0 ran for 1,021 seconds on one RTX 4090 (GPU 6, cscg-qh04) with zero backend fallbacks. Jittor d0fbfc9b6 restored the first microbatch gradients and loss from 294478.0 and resumed at random offset 768 for microbatches 2 through 4 and the first AdamW update. All four losses matched the cuDNN attention control 292676.0 exactly. Of 4,400,896 accumulated gradient values, four exceeded the original tolerance, three in the value projection and one in the gate projection of layer 0. The same 320 zero-location mismatches persisted in the updated parameters and both AdamW moments. Full acceptance remains open.

- 292676.0 report.json SHA-256 `ff48e1d2a7a842b8e89396df07dbb64206f5e8d8e8e614aa273b37ca487e9abe`
- 294627.0 report.json SHA-256 `d90de81b32204052fab8321ea6cd264e815c72c439b056869230a4ee9b59cb0d`
- 294478.0 report.json SHA-256 `876ec413c828e1a10dfb4837dddd922a0bd5e4d34857685527e282764a6c6b9c`
