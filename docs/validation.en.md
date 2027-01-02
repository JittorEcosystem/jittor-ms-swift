# Validation records

[中文](validation.md) · [English](validation.en.md)

Unit tests first; then common workflows, extensions, scaling and specialized tasks.

CUDA acceptance v2 is a separate assessment of existing evidence; earlier test outcomes and failures remain in their original records. Acceptance follows each fixed upstream example and explicitly requested configuration; optional extensions do not block completion. No task status is promoted from the policy change alone. See [testing rules](testing.en.md#cuda-acceptance-v2).

[Support matrix](support.en.md) · [Testing](testing.en.md)

<a id="unit-tests"></a>

## Unit tests

<a id="fully-accepted-unit-tests"></a>

### Official unit test progress

| Collected tests | Fully accepted (all devices) | CUDA fully accepted | CPU / host fully accepted | CUDA L1 passed | CUDA L2 passed | CUDA L3 passed | CUDA L4 passed |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 634 | 401 | 291 | 110 | 290 | 146 | 11 | 33 |

The denominator is the number of collected pytest node IDs at the pinned upstream revision. Full acceptance requires all applicable levels for a node to pass. The CUDA level columns count reviewed evidence in selected public batches. These columns can overlap and should be read individually.

[Deduplicated accepted node IDs](../support/accepted-unit-nodes.json)

[Earlier ordered softmax profile](../support/evidence/mpo-video-l2-319947.en.md) · 306550.0 native phase and 319947.0 only.

[InternVL2.5 MPO image](../support/evidence/mpo-image-326461.json) · PyTorch 323929.0 and Jittor 326461.0 each passed both full responses on one RTX 4090. Transformers 4.46.3 resolved the legacy model type through a process-local Swift alias from internvl2_5 to internvl_chat for this model only. The pinned test and template were unchanged. All 637 parameter tensors matched the checkpoint. All 362 finite arrays matched, including 67 steps of logits. Jittor recorded zero fallbacks. Inference only, with no performance claim. The earlier 279267.0 profile stays separate.

[InternVL2.5 MPO video](../support/evidence/mpo-video-324100.json) · PyTorch 324080.0 and Jittor 324100.0 each passed the full response assertion on one RTX 4090 with Transformers 4.56.2. Both resolved the legacy model name to internvl_chat and kept the original template. The earlier ordered softmax score check remains specific to its configuration.

[December 13 rerun status](validation-status-20261213.en.md)

### LMDeploy · CUDA v2

[Qwen2-VL](../support/evidence/g-astra2-qwen2-vl-20261218.en.md) · [Qwen2.5-VL](../support/evidence/g-astra2-qwen2-5-vl-20261218.en.md)

Both tests passed for the documented configurations. The original assertions and independent comparisons passed. Neither test trains or restores state. Separate latency checks failed. Neither test requires performance, and no speedup is claimed.

<a id="streaming-split-319156"></a>

### Qwen2-7B-Instruct · tests/train/test_sft.py::test_llm_streaming

[Three CUDA steps and timing data](../support/evidence/streaming-split-319156.json) each used one RTX 4090 on qh04. Native 313664.0 passed. Candidate 319065.0 completed 16 updates across 64 microbatches using 128-row FP32 cross-entropy tiles and releasing saved tensors after a single backward pass. The pytest run then failed because oneDNN was missing during the CPU LoRA merge. After merging the saved adapter offline with oneDNN 3.9.1, 319156.0 ran only the final inference call in 236 seconds, peaking at 15,150 MiB with zero fallbacks. Both replies to the greeting were nonempty and differed. No complete candidate pytest pass is counted.

Input IDs, labels and masks matched across all microbatches. Maximum absolute differences were 0.001795 for microbatch loss and 0.001263 for final adapter values. Gradient norms differed from the first logged update. Full gradients and optimizer states were not verified. Loading four shards took about 88 seconds. Within the 134.06-second inference loop, 39 nonoverlapping cache file intervals totaled 131.54 seconds. These timestamps do not isolate compiler time or establish steady-state performance.

The first microbatch loss was 0.33050391 for native and 0.33013940 for the candidate, before any optimizer update. Across 196 final LoRA pairs, the Frobenius norm of the update difference was 32.61% of the native LoRA update norm. In a symmetric decomposition, the B-factor term accounted for 99.86% of the squared difference norm. We report the cross term and checked each pair independently by QR decomposition. These measurements do not identify the first divergent layer.

### Qwen2.5-0.5B-Instruct · tests/train/test_channel.py::test_channel

[CUDA substitution](../support/evidence/channel-327043.en.md) · Both backends completed 93 updates with two synthetic channels. The original 7B case remains open.

### Qwen2-0.5B-Instruct · tests/train/test_packing.py::test_llm

[CUDA substitution](../support/evidence/packing-327240.en.md) · Both backends completed 21 updates, LoRA merging and 11 inference samples. The 7B case remains open.

<a id="grpo-zero2-native-328131"></a>

### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_zero2

[Native substitute 328131.0](../support/evidence/grpo-zero2-native-328131.json) used two RTX 4090 GPUs and DeepSpeed 0.19.7. The original 1.5B run ran out of memory on rank 1 during backward after two steps on both attempts. With 0.5B, both ranks passed pytest after 50 steps on 100 NuminaMath-TIR samples. Nine of 11 logged gradient norms were nonzero. Both optimizer shards passed integrity checks. Each rank reloaded the checkpoint and answered 1 + 1 correctly. The original configuration and Jittor agreement remain unverified.

<a id="grpo-vzero-native-328167"></a>

### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_vllm_zero2

[Native substitute 328167.0](../support/evidence/grpo-vzero-native-328167.json) used two RTX 4090 GPUs with DeepSpeed 0.18.2 and colocated vLLM 0.21.0 in eager mode with sleep level 1 and model and optimizer offload. The original 1.5B run ran out of memory during the first AdamW update. With 0.5B, both ranks passed pytest after 50 steps on 100 NuminaMath-TIR samples. Ten of 11 logged gradient norms were nonzero. Both optimizer shards passed integrity checks. Each rank reloaded the checkpoint and answered 1 + 1 correctly. The original configuration and Jittor agreement remain unverified.

<a id="grpo-vl-native-328120"></a>

### Qwen2-VL-2B-Instruct · tests/train/test_grpo.py::test_mllm_pt

[Native 328120.0](../support/evidence/grpo-vl-native-328120.json) passed pytest on two RTX 4090 GPUs. The run preserved inference column filtering and used model-generated positions for cached decoding. Position length went from 517 to 1. All 100 steps ran and checkpoint inference returned an image description. All 21 logged rewards and gradient norms were zero. The model files at steps 50 and 100 were identical. The optimizer files differed. Learning and Jittor agreement remain unverified.

<a id="grpo-minimal-327685"></a>

### Qwen2-0.5B · tests/train/test_grpo.py::test_grpo_minimal

[Two-step comparison](../support/evidence/grpo-minimal-327685.json) · Native 246821.0 and candidate 327685.0 passed pytest with different runtime fixes on two RTX 4090 GPUs each. Both candidate ranks reported zero backend fallbacks. All 336 saved adapter tensors matched. Both runs had zero rewards, losses and gradient norms throughout, and all 672 final AdamW moment tensors were zero. Completion lengths and the answer to the same inference prompt differed. Numerical and nonzero training agreement remain open.

<a id="freeze-full-vit-328119"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_full_vit · 328119.0

[Five-step comparison](../support/evidence/freeze-full-vit-328119.json) · Both runs used two RTX 4090 GPUs and selected the same 385 vision tensors. Candidate 328119.0 used a serial loader and bounded L2 reduction. Pytest passed with zero backend fallbacks and saved four model shards, optimizer and scheduler. The first logged gradient norm was 136 on native 324945.0 and 62.14 on the candidate. Evaluation token accuracy was 0.5385 on both, but evaluation loss was 1.459 and NaN respectively. Numerical acceptance remains open.

[Peer copy retry](../support/evidence/freeze-full-vit-328654.json) · After the copy began waiting for the destination compute stream, 328605.0 passed eight copy tests and both initial evaluation losses were finite. On two RTX 4090 GPUs, 328654.0 passed pytest, saved four model shards plus optimizer and scheduler states, and recorded zero backend fallbacks. Evaluation loss was 1.476 versus 1.459 on native 324945.0. First-step gradient norm (61.51 versus 136) and evaluation token accuracy (0.5769 versus 0.5385) still differ. Numerical acceptance remains open.

[BF16 LayerNorm training](../support/evidence/freeze-full-vit-330131.json) · On two RTX 4090 GPUs, 330131.0 passed pytest, completed five steps and saved four model shards plus optimizer and scheduler states. The serial loader run recorded 1,235 calls to the width-1280 path and zero fallbacks. Compared with native 324945.0, first-step gradient norm was 60.98 versus 136, evaluation loss was 1.479 versus 1.459, and evaluation token accuracy was 0.5769 versus 0.5385. Numerical parity remains unverified.

[Serial data loading on both sides](../support/evidence/freeze-full-vit-330509.json) · Native 330509.0 and candidate 330131.0 each passed the five-step test on two RTX 4090 GPUs on qh09. The 21 image file hashes matched in order, as did the names and sizes of all 385 trainable tensors. Evaluation token accuracy was 0.5769 for both. Native and candidate evaluation losses were 1.469 and 1.479. First-step gradient norms still differed (137 and 60.98). The file checks do not establish equality of transformed inputs. Numerical acceptance remains open.

<a id="freeze-lora-vit-327884"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit · 327884.0

[Candidate 327884.0](../support/evidence/freeze-lora-vit-327884.json) passed pytest on two RTX 4090 GPUs with zero backend fallbacks. The loader used one worker with deferred prefetch. At each of five steps all 256 visual LoRA tensors changed and had finite gradients and both AdamW moments. The adapter was saved. Logged losses at steps 1 and 5 were 7.416 and 7.73. [Native 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) on one GPU logged 2.416 and 1.016. The native receipt captured only the parent process preview. Offline replay attributed 19 training reads to the worker and one read to validation. The reconstructed first update used seven images for native and three for the candidate. With the corrected sampler, offline replay matched all 19 training batches in order, 40 token and label records including validation, and 20 image grid and pixel records. The original native GPU batch trace is unavailable. The loss gap and resume behavior remain unresolved.

[Evaluation audit](../support/evidence/freeze-vit-eval-327884.json) · Native 324801.0 logged 1.461. Both candidates 327606.0 and 327884.0 logged NaN despite successful pytest exits. Offline label selection retained 12 and 14 targets in both branches on both backends. The saved logs cannot locate the first nonfinite value. This case remains unaccepted.

<a id="freeze-lora-vit-327606"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit

[Candidate 327606.0](../support/evidence/freeze-lora-vit-327606.json) passed pytest on two RTX 4090 GPUs with zero backend fallbacks after the cross-device scalar and cross-entropy checks passed. It completed five updates and saved an adapter. Only 256 LoRA tensors in visual blocks were trainable. The candidate used zero data loader workers instead of one. [Native 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) used one GPU. Original configuration and gradient and optimizer comparisons remain open.

<a id="sequence-resume-328964"></a>

### Qwen2-0.5B · tests/train/test_resume_from_checkpoint.py::test_resume_from_checkpoint

[CUDA evidence](../support/evidence/sequence-resume-328964.json) · Native 327932.0 and candidate 328964.0 each passed on two RTX 4090 GPUs with sequence parallelism and packing. Both ranks trained to step 10 and resumed from step 5 in the same processes. At step 6, the absolute loss differences between uninterrupted and resumed training were 0 and 1.1921e-7 respectively, below 0.01. The candidate recorded zero fallbacks. L1 only. Across frameworks, the maximum loss difference reached 0.045733. Gradient norms and token accuracy also differed. Independent process restart and optimizer state parity remain unverified.

<a id="kto-llm-327545"></a>

### Qwen2-7B-Instruct · tests/train/test_kto.py::test_llm

[CUDA evidence](../support/evidence/kto-llm-327545.json) · Native 251356.0 and candidate 327545.0 each passed pytest on one RTX 4090. The candidate used a distinct training response for the single validation example’s KL comparison. It completed 13 updates, saved checkpoints at 5, 10 and 13, merged LoRA and produced one nonempty response with zero backend fallbacks. All 30 checkpoint files retained their hashes through the merge. L1 covers this adjusted run only. The native KL pair, gradients and optimizer states remain unverified for L2 and L3.

<a id="dpo-mllm-327937"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_rlhf.py::test_mllm

[Training and resume](../support/evidence/dpo-mllm-327937.json) used one RTX 4090 per run. Native 311073.0 ran out of memory on reload and 311312.0 ran inference separately. Candidate 327662.0 used a fused backward and projected only the supervised suffix. After 327846.0 stopped at update 12, 327937.0 restored 392 optimizer states at update 10 and counted the remaining microbatches in groups of 4, 4 and 2. It saved checkpoint 13 and merged LoRA. Reload ran out of memory with zero fallbacks. Validation loss exceeded tolerance at steps 5, 10 and 13. Final candidate loss was 0.59109 versus native 0.64674. In a fresh process, 328070.0 loaded the saved adapter, merged it and generated 27 tokens from 373 input tokens with zero fallbacks. Only counts could be compared with the native inference record. The original test remains open.

[BF16 LayerNorm diagnostic](../support/evidence/dpo-mllm-328441.json) · On one RTX 4090, the same residual input produced two outputs across gradient modes. Preventing fusion into LayerNorm produced one output, also obtained by synchronizing the input. The first scaled microbatch loss changed from 0.17401570 (328270.0) to 0.17328697 (328441.0). Policy and reference matched at 23 of 24 observed layers. The final language normalization still differed. Seven CUDA LayerNorm tests passed. Full DPO acceptance remains open.

[Single-process retry](../support/evidence/dpo-mllm-328497.json) · With the BF16 LayerNorm fix, 328497.0 completed 13 steps on one RTX 4090 with zero backend fallbacks. Evaluation losses at steps 5, 10 and 13 were 0.615166, 0.618951 and 0.613979 versus 0.644718, 0.658619 and 0.646739 on native 311073.0. All three exceeded tolerance. Despite garbage collection, reloading the merged weights required a 130 MiB device copy with only 23 MiB free. Generation was not reached.

<a id="kto-mllm-328009"></a>

### Qwen2-VL-7B-Instruct · tests/train/test_kto.py::test_mllm

[CUDA evidence](../support/evidence/kto-mllm-328009.json) · Native 250949.0 and candidate 328009.0 each passed pytest on one RTX 4090. The native job recorded matching SHA-256 digests for the test and the KTO, RLHF and SFT pipelines. Both runs used the same code to pair the single validation example with a different training response. The candidate used fixed-order vocabulary sums and recomputed gradients in blocks of up to 128 sequence positions. It completed 13 updates, saved checkpoints at 5, 10 and 13, merged LoRA and produced one nonempty response with zero backend fallbacks. All 30 checkpoint files retained their hashes through the merge. L1 covers this adjusted run only. The native KL pair, gradients and optimizer states remain unverified for L2 and L3.

<a id="hf-dpo-327297"></a>

### Qwen2.5-3B-Instruct · tests/megatron/test_rlhf.py::test_hf

[CUDA evidence](../support/evidence/hf-dpo-327297.json) · [Native 321082.0](#execution-astra2-hf-dpo-native-321082) and candidate 327297.0 each passed the official HF DPO test on one RTX 4090 with 100 updates. The candidate recorded zero backend fallbacks. Inputs, labels, positions and step indices matched for all 1,598 microbatches. Maximum absolute differences were 0.0060131 for loss and 0.0024693 for final LoRA weights. L1 only. Native diagnostic 327742.0 matched initial LoRA weights across all 504 tensors. Gradient zero masks differed at 493 and 623 elements for updates one and two. AdamW states also differed. Native losses matched 321082.0 for the first 16 microbatches and diverged after the first update. The cause remains open.

<a id="pt-split-303481"></a>

### Qwen2-7B-Instruct · tests/train/test_pt.py::test_llm

[Candidate run](../support/evidence/pt-candidate-327385.json). Step 327385.0 completed the original pytest on one RTX 4090 with zero recorded backend fallbacks. It matched all 50 native microbatch inputs and accumulation denominators, performed 13 updates, evaluated and saved at steps 5, 10 and 13, merged four shards and completed inference. The DataLoader emitted one warning about single-thread prefetching. The merge used generic CPU kernels in the original host merge phase. The largest absolute microbatch loss difference was 0.000852. Relative gradient L2 errors at microbatches 1, 7 and 50 were 27.52%, 24.73% and 24.77%. Gradient zero masks differed at all three observations. Numerical alignment and full acceptance remain open. No speed claim.

[Native PyTorch run](../support/evidence/pt-native-327304.json) on one RTX 4090. Step 294612.0 ran out of memory during backward. With expandable CUDA segments and 27 checkpoint inputs staged on the host only for microbatch 7, step 327275.0 completed training but ran out of memory loading the merged model. Step 327304.0 also collected unreachable trainer objects before inference. Allocated memory dropped from 14.43 GiB to 18.25 MiB. The original pytest passed with 50 microbatches, 13 updates, three evaluations, LoRA merge and inference. This record covers the native run only.

[Separate CUDA stages](../support/evidence/pt-split-303481.json) on one RTX 4090 per step. Step 303214.0 used an adapted allocator and chunked cross-entropy. It processed 99 training samples in 50 microbatches, made 13 AdamW updates and evaluated at steps 5, 10 and 13. The job failed while saving merged weights. Step 303481.0 resumed from checkpoint 13 and completed the LoRA merge and inference with one nonempty response. All ten checkpoint files matched the preflight hashes. The output manifest lists four merged shards. The two steps lack a single complete pytest run with JUnit, receipt and worker evidence. No acceptance credit.

<a id="gemma3-306559"></a>

### Gemma 3 1B · test_llm.py::test_gemma3

[Template acceptance](../support/evidence/f-astra3-gemma3-llm-profile-20261219.en.md) · 247822.0 and 278070.0 passed the original Swift versus Jinja assertion on each backend. The cross-backend score check below failed.

[Step 306559.0](../support/evidence/gemma3-turns-306559.json) failed on one RTX 4090. Swift and Jinja received identical tokens and produced matching replies within each backend. On native PyTorch, 1,832,069 of 4,194,304 first-turn scores exceeded tolerance across templates despite identical top tokens at all 16 steps. All 128 second-turn score arrays matched across templates.

Across backends the second replies differed. The archived observer recorded 14,491,849 scores outside tolerance out of 28,311,552 over 108 steps with matching input prefixes. Candidate arrays were unavailable for a recount. The cause remains open. No acceptance credit.

[CUDA 13 candidate 318867.0](../support/evidence/gemma3-cuda13-318867.json) matched all 343 native state entries after FP32 SLEEF initialization. The job timed out after recording two score arrays. Both were byte-identical to the previous candidate. L2 remains incomplete.

The two archived Swift steps reproduced 173,279 and 177,709 scores outside tolerance, respectively, out of 262,144 per step. Where native Swift and Jinja scores were bitwise identical, 19,433 and 24,958 candidate scores still exceeded tolerance. Both top tokens matched. The second native template is a diagnostic comparison only.

<a id="janus-316591"></a>

### Janus-Pro-1B

[`test_deepseek_janus_pro_gene`](../support/evidence/f-astra3-janus-profile-20261218.en.md) produced the same two tokens. In steps 316432.0, 316437.0 and 316591.0, 41 of 204,800 scores exceeded tolerance. No L2 credit.

[Three additional candidate runs](../support/evidence/janus-variants-322076.json) matched both native tokens. CUDA 13 (318715.0), full BF16 reduction (320939.0) and the standard FlashAttention entry (322076.0) had 2,592, 2,641 and 780 scores outside tolerance, respectively. The original candidate still had the fewest errors (41). None passed L2.

<a id="prefix-scores-312319"></a>

### Scores at matching prefixes

[CodeGeeX4 template results](../support/evidence/e-astra2-codegeex4-profile-20261218.en.md) cover the two original template flows only. Both Jinja responses reached the token limit.

[Eight archived requests](../support/evidence/prefix-scores-312319.json) cover 311 generation steps with matching inputs. Each of the six jobs used one RTX 4090. All eight requests showed differences beyond the diagnostic threshold at the first token. Only the eighth token of the second CodeGeeX4 request had a different top prediction. Comparison stopped there for that request. These results do not establish L2 parity.

| Model | Native → candidate | Scores above threshold / compared |
|---|---|---:|
| Yi-VL-6B | 312050.0 → 312319.0 | 1,434,798 / 8,896,000 |
| CodeGeeX4 | 312408.0 → 312409.0 | 5,317,579 / 23,793,664 |
| Valley-Eagle-7B | 312834.0 → 312909.0 | 986,395 / 2,275,185 |

The FP64 diagnostic counts scores with `abs(candidate − native) > 0.01 + 0.01 × abs(native)`. The Valley row precedes the separate image check below.

[CodeGeeX4 on CUDA 13](../support/evidence/codegeex4-318809.json) · Step 318809.0 reused native step 312408.0. All 284 state entries and three of four responses matched. The second response first diverged at token 26 instead of token 8. On the same 157 steps, the count above the diagnostic threshold rose from 5,317,579 to 5,416,233 of 23,793,664. L2 remains open.

<a id="gpt-oss-check-313733"></a>

### GPT-OSS-20B · MXFP4

CUDA v2 acceptance covers the identity assertion in the final message only. General quantization quality remains unverified.

[Native 313435.0 and candidate 313733.0](../support/evidence/a-gpt-oss-profile-313733.en.md) produced identical tokens across 128 steps. The original FP32 comparison flagged 9,916,611 of 25,739,264 scores. The FP64 check above placed 2,978 of them exactly at the tolerance boundary, leaving 9,913,633 above it. The largest difference was 4.859375 at step 80. L2 still failed.

[Offline recompilation](../support/evidence/gpt-oss-check-313733.json) reproduced all eight archived SM89 binaries byte for byte. Each native matrix kernel had 72 asynchronous copy instructions in PTX. The candidate kernels had none. Removing the divisibility information for the inner dimension K from a controlled set of eight native attributes also removed all 72 instructions. These static counts do not establish runtime cost or explain the score differences.

[Candidate 319859.0](../support/evidence/gpt-oss-rms-319859.json) used the original GPT-OSS RMSNorm forward method on one RTX 4090. All 460 state entries and 128 generated tokens matched native 313435.0. FP32 violations fell to 9,268,067 of 25,739,264. The FP64 check flagged 9,265,725 scores. The largest difference rose to 5.13427734375 at step 80. L2 still failed.

<a id="qvl-lmdeploy-311553"></a>

### Qwen-VL-Chat · LMDeploy

[CUDA v2 receipts](../support/evidence/qvl-numbered-324222.json) cover the original assertion that the pipeline and Swift captions match within each backend. Native 311553.0 and candidate 311520.0 passed pytest on qh10. Both identified a grey and white kitten. Only the native reply mentioned blue eyes. After an import failure in 324214.0, candidate 324222.0 on qh04 reused the original cache and ran only the pipeline with the picture number restored. Its 285 input tokens, 14 generated tokens and finite scores matched the archived Swift path. Each step used one RTX 4090. Candidate fallback count was zero. This adds no pytest run or cross-backend numerical credit. The test requires no training, recovery or performance measurement.

[Archived scores](../support/evidence/qvl-lmdeploy-311553.json) for `test_lmdeploy_vlm.py::test_qwen_vl` come from native 311553.0 and candidate 311520.0, each on one RTX 4090. The configurations differed. Swift input IDs and image ranges matched. The first 12 generated tokens agreed. Token 13 differed, so the comparison stops at that step. The FP64 check above flagged 1,210,165 / 1,975,168 scores, including 118,577 at step 1. The pipeline inputs had 285 and 280 tokens and were excluded. Cross-backend L2 remains open.

<a id="valley-image-318087"></a>

### Valley-Eagle-7B

[Earlier configuration](../support/evidence/f-astra3-valley-image-profile-20261219.en.md) · 277521.0 / 277776.0

[Original CUDA runs](../support/evidence/prefix-scores-312319.json) · `tests/test_align/test_template/test_vision.py::test_valley` passed under v2 for the adapted configuration. Independent PyTorch 312834.0 on qh08 and Jittor 312909.0 on qh15 each passed pytest on one RTX 4090. Both greeted the user and identified the kitten. All 1,187 state entries, inputs and 15 generated IDs matched. All 2,275,185 scores per side were finite. Candidate fallbacks were zero. The helper returns text without a score assertion. The additional score check still failed. No training, recovery or performance target applies.

[Image scoring records](../support/evidence/valley-image-318087.json) reuse native 312834.0. Step 317952.0 captured the first reply before the vision kernel failed. Step 318087.0 reused that reply and ran only the image request with BF16 head templates 96 and 128. Each step used one RTX 4090. All 1,187 state entries and both replies matched. The FP64 diagnostic guard flagged 313,284 of 1,213,432 scores and 522,078 of 1,061,753 scores. The two steps do not constitute a full L2 pass.

### DeepSeek-R1-Distill-Qwen-1.5B

[Repaired template and scores](../support/evidence/e-astra3-deepseek-r1-profile-20261217.en.md) · 274291.0 passed the template assertion. Step 327121.0 matched all 47,100,160 scores saved by the native phase of 306558.0. The prior candidate failed.

### InternLM-Chat-7B

[Default template](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.en.md) · Native 253519.0 and Jittor 274437.0 each completed both turns. Step 327087.0 captured the replies with legacy caches. This covers template behavior only.

### InternLM3-8B

[ChatML template repair](../support/evidence/e-astra2-internlm3-profile-20261217.en.md) · PyTorch 253709.0 and Jittor 274404.0 passed the Swift/Jinja comparison. In 326918.0 each backend requested a description of the missing image. Wording differed across backends. No numerical or performance claim.

### MiniCPM4-0.5B

[MiniCPM4 repaired template](../support/evidence/e-astra3-minicpm4-profile-20261217.en.md) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09). Both passed Swift and Jinja reply equality. The requests for clarification differed across backends. The unmodified template failed in 304618.0. No numerical or performance credit.

<a id="telechat2-318125"></a>

### TeleChat2-7B-32K

[Pinned pytest receipts](../support/evidence/e-astra2-telechat2-profile-20261219.en.md) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17). Both backends returned the same greeting with Swift and Jinja. Both independent score comparisons exceeded tolerance.

Earlier candidate run [Step 318125.0](../support/evidence/telechat2-318125.json) passed the original template assertion on one RTX 4090. The FP16 loader adaptation disabled automatic graph replay during inference, without reading intermediate layers. Swift and Jinja matched all 21 input and 9 generated tokens with zero backend fallbacks. The replies matched observed run 279415.0. This does not establish that intermediate values are finite or that native scores match. Fixed-build and performance totals are unchanged.

[FP16 score comparison](../support/evidence/telechat2-l2-318178.json) failed L2. Native 318177.0 used FlashAttention 2.8.3.post2 instead of the earlier 2.8.4. Each step used one RTX 4090. All 303 parameters matched the converted checkpoint on both sides. Candidate 318178.0 logged a cast overflow warning, but all collected logits were finite. Both templates matched all nine generated tokens. In each template, 678,243 of 1,179,648 scores exceeded tolerance starting at the first token. The largest absolute difference was 0.03125.

[Ordered FP16 RMSNorm](../support/evidence/telechat2-ordered-318836.json) also failed L2. Candidate 318836.0 reused native scores from 318177.0. Both templates produced the same tokens and replies as the reference. Each had 688,025 of 1,179,648 scores outside tolerance, up 9,782 from 318178.0. The maximum absolute error was 0.0361328125. All scores were finite despite a cast overflow warning.

[Megrez-3B-Omni](../support/evidence/f-astra3-megrez-omni-profile-20261218.en.md) · 276893.0 and 277131.0 matched the 99-character image and audio assertion. A separate score check timed out.

### CUDA vision tests by configuration

Each step used one RTX 4090. Reply comparisons cover the logged Swift messages. Only the original test counts. No model L2, training or performance credit.

| Test | Native | Jittor | Original check | Same replies across backends |
|---|---|---|---|---|
| [test_glm_ocr](../support/evidence/f-astra3-glm-ocr-profile-20261220.en.md) | 281890.0 (qh06) | 282807.0 (qh04) | 424 characters, full reply · Transformers 5.1.0 | Yes |
| [test_paligemma2](../support/evidence/f-astra3-paligemma2-profile-20261220.en.md) | 281911.0 (qh06) | 281915.0 (qh06) | 275 characters, full reply · Transformers 4.47.1 | Yes |
| [test_paddle_ocr_1_5](../support/evidence/f-astra3-paddleocr-vl15-profile-20261220.en.md) | 281891.0 (qh11) | 282659.0 (qh04) | 453 characters, full reply · Transformers 5.0.0 | Yes |
| [test_gemma3n](../support/evidence/f-astra3-gemma3n-profile-20261220.en.md) | 282507.0 (qh04) | 282962.0 (qh04) | 200-character prefix with read-only hooks. 282934.0 failed without hooks · Transformers 4.56.1 | No |
| [test_deepseek_ocr_2](../support/evidence/f-astra3-deepseek-ocr-2-profile-20261218.en.md) | 276101.0 (qh04) | 276486.0 (qh04) | All 415 OCR characters | Yes |
| [test_gemma3_vision](../support/evidence/f-astra3-gemma3-vision-profile-20261218.en.md) | 276152.0 (qh04) | 276281.0 (qh06) | Both templates matched the required 80-character prefix | No |
| [test_gemma4](../support/evidence/f-astra3-gemma4-vision-profile-20261218.en.md) | 276674.0 (qh06) | 277336.0 (qh04) | Printed kitten description without an equality assertion | No |
| [test_interns1](../support/evidence/f-astra3-intern-s1-mini-profile-20261218.en.md) | 276181.0 (qh04) | 276401.0 (qh04) | Both templates ran. The assertion compared the default reply with the HF reply prefixed by `<think>` | Yes |
| [test_llava](../support/evidence/f-astra3-llava-next-profile-20261218.en.md) | 276932.0 (qh06) | 277314.0 (qh04) | Image follow-up described a kitten without an equality assertion | Yes |
| [test_llava_hf](../support/evidence/f-astra3-llava-hf-profile-20261218.en.md) | 276791.0 (qh06) | 277165.0 (qh06) | Matching 26-character template replies | Yes |
| [test_llava_onevision1_5](../support/evidence/f-astra3-llava-onevision-15-profile-20261218.en.md) | 276302.0 (qh04) | 276722.0 (qh06) | Matching 605-character template replies | Yes |
| [test_medgemma3_vision](../support/evidence/f-astra3-medgemma3-vision-profile-20261219.en.md) | 276373.0 (qh04) | 277723.0 (qh06) | Matching 557-character template replies | Yes |
| [test_minicpmv](../support/evidence/f-astra3-minicpm-v-4-profile-20261218.en.md) | 276115.0 (qh04) | 276631.0 (qh06) | Matched the required 100-character prefix | No |
| [test_ovis1_6_llama3](../support/evidence/f-astra3-ovis16-siglip-profile-20261219.en.md) | 278205.0 (qh15) | 278902.0 (qh06) | Full 70-character default reply plus a Jinja run | Yes |
| [test_paligemma](../support/evidence/f-astra3-paligemma-profile-20261218.en.md) | 276173.0 (qh04) | 276321.0 (qh04) | Exact cat label and four location tokens | Yes |
| [test_phi3_vision](../support/evidence/f-astra3-phi35-vision-profile-20261218.en.md) | 276141.0 (qh04) | 276841.0 (qh06) | Both templates described a kitten without an equality assertion | No |
| [test_phi4_vision](../support/evidence/f-astra3-phi4-vision-profile-20261219.en.md) | 276767.0 (qh09) | 278044.0 (qh06) | Full image caption and audio transcription | Yes |
| [test_sailvl2](../support/evidence/f-astra3-sailvl2-cudnn19-profile-20261219.en.md) | 278138.0 (qh04) | 278472.0 (qh09) | Required passage present in the reply | No |
| [test_sensenova_si](../support/evidence/f-astra3-sensenova-si-profile-20261218.en.md) | 276959.0 (qh06) | 277333.0 (qh04) | Matching seven-character template replies | Yes |
| [test_doc_owl2](../support/evidence/f-astra3-docowl2-attention-profile-20261219.en.md) | 278338.0 (qh04) | 278567.0 (qh09) | Text-only turn followed by the full 450-character assertion on six pages with vision attention in groups of four crops | Yes |
| [test_keye_vl](../support/evidence/f-astra3-keye-vl-profile-20261219.en.md) | 277854.0 (qh06) | 277911.0 (qh06) | Two images with vision SDPA. Both backends matched Swift to Jinja and distinguished the kitten from the sheep with different wording | No |
| [test_keye_vl_1_5](../support/evidence/f-astra3-keye-vl-15-image-profile-20261219.en.md) | 276045.0 (qh06) | 278096.0 (qh04) | Candidate vision SDPA on one image. Both matched the required 200-character prefix | Yes |
| [test_mplug_owl3](../support/evidence/f-astra3-mplug-owl3-profile-20261219.en.md) | 276839.0 (qh06) | 277572.0 (qh04) | Candidate handles an absent hook table. Both templates matched on the 10-character reply | Yes |
| [test_glyph](../support/evidence/f-astra3-glyph-profile-20261219.en.md) | 277580.0 (qh04) | 277890.0 (qh04) | One /nothink marker per prompt with thinking disabled. Both templates matched within each backend. Wording differed across backends | No |
| [test_qwen2_5_vl_batch_infer](../support/evidence/f-astra3-qwen25-vl-batch-profile-20261219.en.md) | 277556.0 (qh04) | 277951.0 (qh06) | Processor frame rate on both sides. Each image and video batch matched direct generation on its backend. Image descriptions differed across backends | No |

### Other CUDA checks

[InternVL3-8B](../support/evidence/b-astra2-internvl3-8b-profile-20261218.en.md) · 249391.0 / 277208.0. Both templates matched on the 48-character follow-up across both backends.

[Qwen3-VL-4B](../support/evidence/f-astra3-qwen3-vl-profile-20261218.en.md) · 271505.0 / 276128.0. Default, Jinja and HF replies matched within each backend. Wording differed across backends.

[HunyuanOCR](../support/evidence/f-astra3-hunyuanocr-profile-20261218.en.md) · 275348.0 / 275444.0. Both templates returned the same 266 characters on both backends. Only the scoped text assertion counts.

[UI-TARS](../support/evidence/f-astra3-ui-tars-profile-20261218.en.md) · 275432.0 / 275619.0. Both templates returned the same click at (246, 113) on both backends. Only the scoped text assertion counts.

[Qwen2.5-VL video](../support/evidence/cuda-unit-312953.en.md) · 307014.0 / 312953.0. Both passed the full text assertion. Load checks 324037.0 and 324056.0 matched all 824 source tensors. The unused language cache differs. No full sequence score credit.

[DeepSeek-OCR](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.en.md) · 274299.0 / 277991.0. Both backends matched all 420 characters with FlashAttention 2.

[Ovis2](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.en.md) · 278141.0 / 278701.0. Both backends matched the original 200-character prefix using math SDPA.

[dots.ocr](../support/evidence/f-astra3-dots-ocr-profile-20261218.en.md) · 275359.0 / 275802.0. Swift and Jinja matched within each backend. Replies differed across backends. Only the scoped text assertion counts.

[Unlimited-OCR](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.en.md) · 275395.0 / 278000.0. Both printed OCR text and reached the original generation limit inside the sixth box.

[Janus-Pro-7B](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.en.md) · 278103.0 / 278399.0. Both backends matched all 114 characters with math SDPA.

<a id="chatglm4-317620"></a>

### ChatGLM4

[Two-turn agent and template comparisons](../support/evidence/chatglm4-317620.json) each used one RTX 4090 per step. Native steps 317620.0 and 317621.0 used model-managed KV tuples after empty caches broke 317551.0 and 317540.0. Agent candidate 317550.0 matched all 70 tokens and both messages, but 6,166,719 of 10,608,640 scores exceeded tolerance. Template candidate 317539.0 failed the original assertion. Swift and Jinja diverged at token 32 of turn two. Neither case passed L2.

[Pinned template test](../support/evidence/e-astra2-chatglm4-profile-20261218.en.md) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04). Both passed the original assertion. Both requested an image description with different wording.

The [BF16 template rerun](../support/evidence/chatglm4-317820.json) passed the original assertion on one RTX 4090 in step 317820.0. With CUDA threads set to 1024, shared reduction mode 2 and lazy execution disabled, Swift and Jinja matched all 56 score vectors. The rotary cache and TorchScript adaptations remained in place. Against 317621.0, token 32 of turn two differed and 7,278,364 of 14,548,992 scores over shared prefixes exceeded the comparison limits. This adds no unmodified baseline or L2 credit.

[CUDA 13 template comparison](../support/evidence/chatglm4-318770.json) · Candidate step 318770.0 reused native step 317621.0 and ran on one RTX 4090 without fallback. With cuBLAS 13.1.0.3 and lossless BF16 rotary buffer conversion, Swift and Jinja matched all 110 generated tokens and both replies. Of 16,670,720 scores, 7,641,714 exceeded tolerance (maximum absolute difference 0.296875). L2 remains open. The original test was not repeated.

[Agent 318895.0](../support/evidence/chatglm4-agent-318895.json) used shared reduction on one RTX 4090. The first 18 generated tokens matched 317620.0. At token 19 the candidate chose realtime_aqi for Beijing instead of weather for both cities. Across 19 comparable steps, 1,579,578 of 2,879,488 scores exceeded tolerance. The second prompts differed. L2 failed.

<a id="mimo-317410"></a>

### MiMo-7B-RL-0530

[Pinned template test](../support/evidence/e-astra2-mimo-profile-20261218.en.md) · 324041.0 (cscg-qh06) / 317410.0 (cscg-qh15). Both passed the original assertion. Both reached the 128-token cap while reasoning. Final answers were not evaluated.

[Candidate 317410.0 and native scores 317411.0](../support/evidence/mimo-scores-317410.json) each used one RTX 4090. The pinned BF16 candidate passed the original Swift/Jinja assertion without fallback. Native pytest 253602.0 was reused. All 451 parameters matched. For each template the first 128 steps matched exactly. On the second prompt, 979,685 of 1,820,160 scores exceeded the bounds over 12 matching prefixes. Token 12 diverged. L2 failed.

[Second-turn comparison](../support/evidence/mimo-split-318738.json) · Step 318738.0 used one RTX 4090, CUDA 13.0 and cuBLAS 13.1.0.3 with zero fallbacks. Both templates reused the verified conversation and all 168 input tokens. All 38,830,080 second-turn BF16 scores matched native step 317411.0 exactly. Including the first turn from 317410.0, all 77,660,160 scores matched across 512 steps. The turns used different candidate configurations, so the pinned L2 count is unchanged.

[CUDA 13 comparison](../support/evidence/mimo-cu13-318948.json) · Steps 318948.0 and 318738.0 each used one RTX 4090. Both loaded the same four Jittor and FlashAttention libraries with zero fallbacks. The first reply matched the context used for the second turn. All 77,660,160 BF16 scores across both templates matched 317411.0 exactly. Native pytest 253602.0 moved two imports and logger initialization to module scope. The helper and test ASTs match the pinned source. These separate scoring runs do not change the earlier failure or the pinned count.

[MiMo timing](../support/evidence/mimo-timing-322364.json) · Step 322364.0 ran both backends on the same RTX 4090. Each sample sums the synchronized two-turn Swift and Jinja calls, excluding loading. After two warmups, five samples gave medians of 12.3805 s for native and 19.5195 s for the candidate (1.577×). Peak memory sampled every 100 ms including loading was 15516 and 15658 MiB (1.009×). All 28 requests per backend matched the archived prompt and generation IDs. The candidate recorded zero fallbacks. The adapted CUDA 13 configuration met the 3× time and 2× memory limits. The pinned count is unchanged.

[CUDA 13 direct packed adapter](../support/evidence/mimo-direct-322391.json) · Step 322391.0 on one RTX 4090 reused the 168-token second-turn prompt and native reference 317411.0. Both templates diverged at token 12. Each had 933,486 of 1,820,160 scores outside the BF16 tolerance through that step. The first step already had a maximum absolute difference of 0.5. The four loaded libraries matched 318738.0, but the physical GPUs differed. The earlier match applies only to the separate prefill and decode paths. No additional acceptance credit.

[MiMo with square causal prefill](../support/evidence/mimo-packed-323521.json) · Step 323521.0 reused the Guard split-KV fix from King-Wood-Shen/jittor commit 873ab3b in the CUDA 13 direct packed path. On one RTX 4090, both templates matched native step 317411.0 for all 128 second-turn tokens and all 38,830,080 BF16 scores. The run recorded zero fallbacks and a sampled peak of 15,662 MiB. This result covers the second turn only. First-turn scores and timings from other configurations remain separate.

[MiMo two-turn score comparison](../support/evidence/mimo-packed-323539.json) · Step 323539.0 supplied the first turn for the same direct packed fix as 323521.0. Each step used one RTX 4090. The four loaded library hashes matched, and the first response matched the second prompt history. Across Swift and Jinja, all 512 generated tokens and 77,660,160 BF16 scores matched native step 317411.0 exactly. The two turns ran separately. The fixed-version acceptance count is unchanged.

[MiMo direct packed timing](../support/evidence/mimo-timing-323546.json) · Step 323546.0 ran both backends on the same RTX 4090. Each sample sums the synchronized two-turn Swift and Jinja calls, excluding loading. After two warmups, five samples gave medians of 12.6869 s for native and 20.4294 s for the candidate (1.610×). Peak memory sampled every 100 ms including loading was 15516 and 15658 MiB (1.009×). All 28 requests per backend matched the archived prompt and generation IDs. The candidate recorded zero fallbacks. The CUDA 13 configuration with the Guard prefill fix met the 3× time and 2× memory limits. The pinned count is unchanged.

<a id="offload-314602"></a>

### MiniCPM-V 2.5

[`test_minicpmv_2_5`](../support/evidence/cuda-unit-314602.en.md) passed with runtime fixes in 314545.0 and 314602.0, each on one RTX 4090. In 316273.0 and 316274.0 all 64 tokens matched, but scores differed. [Native 317251.0](../support/evidence/minicpmv25-scores-317251.json) matched the V1 runner, Triton attention and synchronous scheduling of 316274.0. All 64 tokens still matched. Scores beyond tolerance fell from 6,919 to 3,409 of 8,208,384. The two native runs differed beyond tolerance at 3,291 positions. Of 1,157,251 positions where they agreed exactly, the candidate exceeded tolerance at 7. L2 failed. The scoped text test is accepted under v2.

[MiniCPM-V 2.5 score comparison](../support/evidence/minicpmv25-variants-320386.json) · With 317251.0 as the reference, vision SDPA (318967.0) had 4,961 scores outside tolerance and FP32 vision GELU (319739.0) had 3,574. The CUDA 13 run (320386.0) reproduced every baseline score. All four candidates exceeded tolerance at the same 61 positions, including 3 where all four also exceeded tolerance against 316273.0. L2 remains open.

<a id="candidate-314744"></a>

### Keye-VL-8B-Preview

[`test_keye_vl`](../support/evidence/cuda-unit-314744.en.md) passed on one RTX 4090 in adapted candidate step 314744.0. Native 314626.0 failed the text assertion. [Native 316921.0](../support/evidence/cuda-unit-316921.json) passed the unchanged first-200-character assertion on one RTX 4090 with the V1 runner, Triton attention and synchronous scheduling. Peak usage was 14880 MiB. Both adapted functional checks passed. [Score captures 317108.0 and 317109.0](../support/evidence/keye-scores-317108.json) matched on all 64 generated tokens. Differences exceeded tolerance from the first step, affecting 4,002,253 of 9,723,904 scores with a maximum absolute error of 0.75. L2 failed. The scoped text test is accepted under v2.

[Vision attention and position embeddings](../support/evidence/keye-vision-319017.json) · Each follow-up used one RTX 4090. In 318992.0 all 9,723,904 scores matched candidate 317109.0. Restoring BF16 position embeddings in 319017.0 also changed FlashAttention dispatch. Across the first 30 steps, 686,838 scores returned within tolerance of native 317108.0 and 750,905 moved outside it. At step 30 token 279 overtook 803 without a tie. L2 failed.

<a id="reward-contract-305037"></a>

### Reward model assertions

[Upstream fc10c3e](https://github.com/modelscope/ms-swift/commit/fc10c3e077f2619874f6788b7b09e141561fc09e) changed response content from `str(pred)` to `pred`. Four assertions in `test_llm.py` still expect strings at ff512877. [Eight historical single-GPU steps](../support/evidence/reward-contract-305037.json) show that formatting alone cannot recover the expected scores. No new pass is counted.

- `test_internlm2_reward` returned 0.489501953125 on native 247787.0. After conversion to strings, native 304488.0 and candidate 305037.0 both missed 0.48681640625 despite identical inputs and masks. With the vectors saved in 248399.0, changing only the order of FP32 additions cannot bridge the 11 FP16 intervals.
- `test_qwen2_5_prm` returned identical lists for both native templates in 278942.0. The last three values differed from the assertion by −0.00390625, +0.00390625 and +0.00390625.
- `test_skywork_reward` used a historical file with relocated imports in 253652.0. Both values were 0.125 low. Diagnostics 253664.0 and 253805.0 also missed the targets. Neither Skywork nor PRM has a candidate verdict here.
- `test_qwen2_reward` expects two different strings. The [offline input comparison](../support/evidence/qwen2-reward-inputs.json) reconstructed 425 tokens for the historical Swift template and 426 for Jinja. After the [ChatML suffix change](https://github.com/modelscope/ms-swift/commit/0b6aee8639a7438e763912684ec702d41f2bba3f), both templates on both backends produced the same 426 IDs and attention mask. The last token is a newline. The 72B model was not run.

<a id="minicpmo-video-314742"></a>

### MiniCPM-o 2.6 · test_minicpmo_2_6_video

[Native 314741.0 and candidate 314742.0](../support/evidence/minicpmo-video-314742.json) each used one RTX 4090 and a 9 GiB weight offload budget. Both failed the original exact-text assertion. Offline preprocessing matched across 83 prompt tokens, 10 frames and 30 image tiles. The expected text and both replies each re-encoded to 64 tokens. The native reply first differed at re-encoded token 12 and the candidate at token 21. Both diverged before the length limit. The language attention backends differed, so the cause remains unresolved.

<a id="candidate-314748"></a>

### MiniCPM-V 2.6

[`test_minicpmv_2_6`](../support/evidence/cuda-unit-314748.en.md) passed on one RTX 4090 in adapted candidate step 314748.0. Native steps 314338.0 and 316492.0 failed the text assertion. Native step 321231.0 passed with MATH vision attention on one RTX 4090. All 64 tokens matched, but 1,362,741 scores exceeded tolerance. The scoped text test is accepted under v2.

<a id="offload-315396"></a>

### GLM-4V-9B

[`test_glm4v`](../support/evidence/cuda-unit-315396.en.md) passed with runtime fixes in 315125.0 and 315396.0, each on one RTX 4090. The first token mismatch in 316066.0 / 315929.0 was at position 51. Numerical L2 failed. The scoped response passed under v2 after checking the corrected input path.

[Matched V1 reference](../support/evidence/glm4v-v1-319512.json) · Native 319512.0 confirmed the step 51 mismatch. Two candidate tokens tied for the highest score. L2 remains open.

<a id="offload-315450"></a>

### Qwen2.5-Omni

[`test_qwen2_5_omni`](../support/evidence/cuda-unit-315450.en.md) passed with runtime fixes in 314248.0 and 315450.0, each on one RTX 4090. The first token mismatch in 316067.0 / 316017.0 was at position 13. Numerical L2 failed. The scoped response passed under v2 after checking the corrected input path.

[Vision SDPA check](../support/evidence/omni-sdpa-319002.json) · Candidate 319002.0 ran on one RTX 4090 with no backend fallback. Both candidates picked token 323 at position 13 where native picked 11. Against 316067.0, scores outside tolerance rose from 1,124,801 to 1,338,765 of 1,976,832. Offline, both processors produced identical BF16 video patches and rotary tables. The projection differed at 6,689 of 13,777,920 values, all within tolerance. This does not explain the CUDA mismatch. L2 remains open.

[Synchronous V1](../support/evidence/omni-v1-319431.json) · Native 319431.0 and candidate 316017.0 first differed at token 27, where two candidate scores tied. L2 remains open.

[SDPA comparison](../support/evidence/omni-runtime-320500.json) · Against native 319431.0, candidate 320500.0 first diverged at token 13, choosing 11 when 11 and 323 tied. Through that step, 1,053,611 of 1,976,832 scores exceeded tolerance, up from 1,012,863 for 319002.0. L2 remains open.

<a id="offload-315681"></a>

### Qwen2-Audio

[`test_qwen2_audio`](../support/evidence/cuda-unit-315681.en.md) passed with runtime fixes in 315541.0 and 315681.0, each on one RTX 4090. In 316111.0 and 316112.0 all 17 tokens through EOS matched, but scores differed. Numerical L2 failed. The scoped response passed under v2.

[Matched V1 comparison](../support/evidence/audio-v1-319426.json) · Native 319426.0 matched all 17 candidate tokens. Of 2,652,544 scores, 1,283,823 exceeded tolerance.

[Candidate 320473.0](../support/evidence/audio-runtime-320473.json) matched all 17 tokens against the same reference. The count outside tolerance fell to 986,040, but maximum absolute error rose to 0.5. L2 remains open.

<a id="offload-319377"></a>

### Kimi-VL-A3B-Instruct

[`test_kimi_vl`](../support/evidence/cuda-unit-319377.en.md) passed with runtime fixes in 315247.0 and 319377.0, each on one RTX 4090. Native 319395.0 and candidate 319392.0 first differed at token 50. With expanded KV, native 319416.0 matched all 64 candidate tokens. L2 failed. The scoped response passed under v2.

<a id="offload-320740"></a>

### GLM-4.1V · vLLM

[`test_glm4_1v`](../support/evidence/cuda-unit-320740.en.md) passed in adapted steps 314868.0 and 320740.0 on one RTX 4090 each. Both replies and both position grids matched. The matched V1 comparison failed token-level L2, with the first different choice at step 64. The scoped response passed under v2.

[Four candidate configurations](../support/evidence/glm41-variants-321033.json) · All four matched native 320776.0 for 63 tokens, then chose 13 instead of 323. Both scores were within tolerance at step 64, but all four exceeded tolerance at 45,869 common positions in step 1 alone. Baseline 320777.0 had the fewest errors across 64 steps. L2 remains open.

<a id="vl-deploy-314030"></a>

### Qwen2-VL deployment with fixes

[`test_vllm_vlm`](../support/evidence/cuda-unit-314030.en.md) passed on one RTX 4090 per step (313761.0 and 314030.0). Streaming diverged at token 7. CUDA v2 counts the scoped interface at L1 only. [Score replay](../support/evidence/qwen2-vl-cache-330175.json) confirmed 736 cached tokens on both backends.

[V2 score comparison](../support/evidence/qwen2-vl-v2-318315.json) reused the native output. Candidate step 318315.0 used one RTX 4090. All 26 non-streaming tokens matched. Streaming diverged at token 7. Under the same reconstructed noise, the two leading tokens switched order after sampling because the score gaps (1.125 and 1.250) fell on opposite sides of 1.146924. Runtime draws were not recorded. Engine initialization took 301.66 s and the two requests took 5.82 s. L2 remains open.

[Matched V2 settings](../support/evidence/qwen2-vl-v2-319644.json) · Native step 319644.0 reused candidate scores from 318315.0. Each step used one RTX 4090 with eager execution, Triton text attention and synchronous scheduling. All 26 non-streaming and 24 streaming tokens matched. Both selected “图片” at streaming step 7. The top-five sets differed at five of 50 positions. The largest absolute log-probability difference among 245 shared entries was 0.331790. The original pytest runs were retained. L2 remains open.

[QuickGELU precision check](../support/evidence/qwen2-vl-quickgelu-319688.json) · Candidate step 319688.0 used one RTX 4090 and rounded the vision activation to BF16 only at the output. All 50 generated tokens matched native step 319644.0. Across 241 top-five entries shared by the three runs, mean absolute log-probability error was 0.069482 for 318315.0 and 0.087791 for 319688.0. The earlier candidate remains the reference. L2 remains open.

<a id="astra3-repaired-templates"></a>

### Repaired CUDA templates

These functional checks use separate revisions or runtime profiles and are excluded from pinned counts.

[XComposer 2.5 image branch](../support/evidence/xcomposer-image-327213.en.md) · All 24 tokens matched in 326912.0 and 327213.0. Six tensors were excluded. The original test remains open.

[Phi-4 Mini comparison](../support/evidence/e-astra3-phi4-mini-20261217.en.md) · The six Phi-4 shards require 27.3 GiB for weights alone. The two test bodies differ only in model ID. For test_phi4_mini, PyTorch 247748.0 and Jittor 273882.5 each used one RTX 4090 and passed the second-turn equality assertion across templates. This L1 result counts once, under test_phi4_mini. The original test_phi4 remains open.

[Mistral 7B template comparison](../support/evidence/mistral-7b-328591.json) · For test_mistral_small, PyTorch 328571.0 and Jittor 328591.0 each used one RTX 4090 with Mistral-7B-Instruct-v0.3 in BF16 and the mistral_nemo template. Swift and Jinja produced identical tokens in both turns on both backends. Jittor recorded zero fallbacks. The earlier 7B run 327266.0 failed with the llama template. The original 24B case remains open.

[TeleChat-7B resource substitute](../support/evidence/telechat-7b-328349.json) · In test_telechat, PyTorch 328343.0 and Jittor 328349.0 each used one RTX 4090 with FP16 weights. Both matched the required 207-character answer exactly. Jittor recorded zero fallbacks. The 12B case remains open.

[Qwen tool calls and Kimi-Dev template controls](../support/evidence/template-controls-327676.en.md) · Tool arguments matched. The Coder replies differed in humidity detail. All three original cases remain open.

<a id="qwen38-vision-328692"></a>

[Qwen3.8 vision templates with 0.8B weights](../support/evidence/qwen38-vision-328692.json) · Native 328192.0 and candidate 328692.0 each used one RTX 4090. Swift and Jinja replies matched within each backend. All four replies identified the cat, but wording differed across backends. The candidate used local shared reductions in normalization and linear attention with zero backend fallbacks. The original 27B test remains open.

[Qwen3.8 text templates with 0.8B weights](../support/evidence/qwen38-text-327178.en.md) · Both backends matched all three effort encodings and the arithmetic reply. Both 27B tests remain open.

[MedGemma 4B substitution](../support/evidence/medgemma-4b-327205.en.md) · All four replies matched across both templates and backends. The 27B text test remains open.

[Intern-S1-mini video](../support/evidence/a-interns1-20261219.en.md) · Native 276914.0 and Jittor 278029.0 both described the seated baby and book and passed the default/HF prefix assertion. Synchronous CUDA L1 only. The separate logits comparison failed.

[mPLUG-Owl2.1](../support/evidence/cuda-unit-329732.en.md) · Native 329591.0 and Jittor 329732.0 identified the kitten with the same 13-token answer. CUDA L1.

[Step3-VL-10B](../support/evidence/cuda-unit-328676.en.md) · Native 328375.0 and Jittor 328676.0 produced identical 128-token descriptions with both templates after BF16 loading was corrected. L1 only.

[Llama 3.2 Vision 11B](../support/evidence/cuda-unit-327488.en.md) · Native 327454.0 and Jittor 327488.0 returned the same kitten description with Swift and Jinja. The first-turn greetings differed across backends. L1 only.

[Ovis 1.6 Gemma2](../support/evidence/cuda-unit-327207.en.md) · Swift and Jinja agreed within each backend. Native 318115.0 and Jittor 327207.0 generated 49 and 44 tokens in their image replies respectively. L1 only.

[Vision template token comparison](../support/evidence/vision-template-ids-20261229.en.md) · All recorded input IDs matched. Generated IDs matched in 46 of 64 sequences across 34 tests. No additional L2 credit.

[Qwen3-VL-4B image decoding](../support/evidence/qwen3-vl-decode-20261230.json) · Offline reconstruction matched all 590 prompt IDs and 3,538,944 image values. Both configurations selected greedy decoding. The original Swift and Jinja traces diverged at token 4 across backends (31619 vs 3265). Numerical acceptance remains open.

[Device and loading review](../support/evidence/vision-template-devices-20261230.json) · All 68 Steps used one RTX 4090 each. Across 65 Steps, 11,552 memory samples matched the assigned devices and recorded peaks. Three Steps reported runtime peaks only. Both backends reported newly initialized rotary frequencies in all 32 DocOwl2 layers and vision position IDs in DeepSeek-OCR and Unlimited-OCR. These warnings do not establish the loaded values. Both DotsOCR logs warned about sliding window support in SDPA.

[DeepSeek-VL2 Tiny](../support/evidence/cuda-unit-304709.en.md) · Native step 318896.0 and Jittor step 304709.0 passed the full response assertion on one RTX 4090 each. The caption test is accepted under v2. Token scores remain unverified.

[DeepSeek-OCR comparison](../support/evidence/cuda-unit-300951.en.md) · Native step 318831.0 and Jittor step 300951.0 each passed on one RTX 4090. The test prints the reply. The first difference between the native IDs and the re-encoded Jittor reply appeared at token 21. Only the print test counts under v2.

[dots.ocr and Qwen3-VL-4B](../support/evidence/vision-offline-weights-20261230.json) · Both offline loads matched all 643 and 713 parameter tensors in the respective archives. Each model had a one-ULP difference in one rotary frequency. Historical CUDA outputs first differed at tokens 1 and 4, respectively. The cause remains open.

[Ovis2 visual head](../support/evidence/ovis2-head-319031.json) · In 319031.0, a separate normalization kernel on one RTX 4090 matched all 2,621,240 values in 40 saved rows using device rsqrtf. The FP64 inverse square root variant differed at 11 values. The full softmax remains open.

[MiniCPM-o video template](../support/evidence/minicpmo-template-prefix-314041.json) · Both native templates agreed in 313971.0 but failed the exact-text assertion. At token 65, probe 314041.0 scored the observed token 89 and the expected token 88.5. SDPA and eager attention differed on 67,034 of 100,352 values with identical Q/K/V inputs. The cause of the text mismatch remains open.

[GLM-4.1V template inputs](../support/evidence/glm41v-template-inputs-20261230.json) · The original resize differed on 2,013,898 of 8,128,512 values. With isolated uint8 antialiasing and per-axis rounding, both Swift and Jinja matched the native pixel values, 1,747 IDs, masks, positions and grids offline. CUDA remains unverified.

[Offline position checks](../support/evidence/vision-position-controls-20261230.json) · For each of DeepSeek-OCR and Unlimited-OCR, both loaders agreed on 2,710 parameters, 13 buffers and all 257 position IDs. Local position interpolation still differed at 385 and 346 values respectively. An independent calculation reproduced the native tables. In the isolated DocOwl2 rotary module, 10 of 511,744 FP16 prompt values differed on pages 1 and 3. All 44 rows added beyond position 2,047 matched. These checks establish no CUDA score parity.

[Embedding checks](../support/evidence/vision-template-lookups-20261230.json) · For GLM-OCR, PaddleOCR-VL-1.5 and PaliGemma2, checkpoint rows selected by the recorded tokens reproduced all 30 sampled native CUDA embedding hashes. PaddleOCR-VL-1.5 processed the full prefix at each sample. The other two models used a single token after prefill. All 1,845 named parameter tensors matched across offline loads. PaliGemma2 rotary frequencies differed, but BF16 sine and cosine values matched at all 1,028 prompt positions. Jittor CUDA logits remain unverified.

| Model and evidence | Official test | CUDA Step | Functional check | Numerical check L2 (native → Jittor) |
|---|---|---|---|---|
| [Janus-Pro-1B (interactive)](../support/evidence/f-astra3-janus-profile-20261218.en.md) | `test_deepseek_janus_pro_gene` | `275928.0` | Passed | — |
| [Yi-VL-6B](../support/evidence/f-astra3-yi-vl-profile-20261219.en.md) | `test_yi_vl` | `277438.0` | Passed | — |

A dash means no L2 pass is recorded for this profile. Only the successful native phase of 269091.0 is reused. Its job failed on an earlier candidate.

Each step used one RTX 4090 with zero fallbacks. Janus-Pro-1B checks interactive image input only. Image generation and answer correctness remain unverified. These checks do not establish numerical or performance parity.

[Video and audio diagnostics](../support/evidence/a-video-audio-boundaries-20261222.md) matched all 27 Keye-VL 1.5 encoder layers. The first generated token mismatch was at position 60. After the frame 0 pre_norm mismatch on 287350.0, step 290185.0 matched all 19 frame normalizations. The first projection differed there. A [cuBLASLt 13.1.0 replay](../support/evidence/a-keye-projection-20261223.md) matched all 78 video observations on 290390.0. Step 292315.0 matched all 106 observations from pixels through projection on one GPU. The two-GPU model still diverged. Gemma3n step 287341.0 matched all 28 first-block observations with explicit transposed input storage for the projection. Step 291324.0 reproduced 109,359 projection differences by changing only the convolution output layout. Step 291820.0 matched all 28 observations using the original Gemma3n block and its unmodified projection. Step 292623.0 matched all 28 observations in the second audio block. Both L2 checks remain open.

Gemma3n passed with read-only layer capture enabled. The earlier run without layer capture failed the prefix assertion.

[MiniCPM-V 4.6](../support/evidence/f-astra2-minicpmv46-l2-20261223.en.md) passed configured CUDA L2 in 281061.0 and 291034.0. After adjusting single-row RMSNorm, both templates matched all 128 generated IDs and all 63,512,064 scores combined. Same-GPU latency ratios of 3.590 / 3.941 for Swift and Jinja in 291215 exceeded the 3× L4 limit. With a persistent resize worker, [same-GPU L4](../support/evidence/f-astra2-minicpmv46-l4-20261223.en.md) passed in 291439.0 and 291439.1.

[InternVL2-2B](../support/evidence/g-astra2-internvl2-20261218.en.md) and [InternVL2.5-4B](../support/evidence/g-astra2-internvl25-4b-20261219.en.md) passed CUDA L2 for one Swift image request each. With isolated FP16 LayerNorm at width 4096, all 6,015,945 and 9,555,462 generation scores matched in 287339.0 and 287340.0 respectively.

[XComposer2.5 vision loading](../support/evidence/xcomposer-vision-loading-311375.json) · Both one-GPU runs failed before generation. Native 311375.0 failed the state finiteness check and Jittor 311376.0 lacked meta loading for the CLIP checkpoint. The main weights cover 389 of 391 CLIP entries. The two remaining layer norm tensors contain 1,269 infinities in the original file. A separate offline Transformers 4.56.2 reproducer left both tensors uninitialized. The native CUDA log did not identify the failing tensor. No pass credit.

[UI-TARS inputs and rotary embeddings](../support/evidence/ui-tars-input-rotary-20261230.json) · Swift and Jinja reproduced the 1,513 prompt IDs from 275432.0 and 275619.0. Both backends matched on six input fields. For the prompt and 74 projected decode positions, all 406,272 selected BF16 sine and cosine values matched offline. In FP32, 19,848 differed. All four archived replies decoded to the logged text. Each ended with EOS at token 75 and requested a click at (246, 113). No GUI action was executed. CUDA score parity remains unverified.

[Llama 3.2 prompt comparison](../support/evidence/cuda-unit-311527.en.md) · CUDA v2 accepts template equality within each recorded engine. The first prompt changed by one date token between 311348.0 and 311527.0. Within 311348.0, repeating position 38 changed 48 of 49 tensor digests with identical token and KV slots. Native prompt IDs remain unavailable.

[PaliGemma and Keye-VL-1.5 offline checks](../support/evidence/vision-offline-checks-276321.json) · Both PaliGemma processors matched on 260 input IDs, token types, masks and 150,528 FP32 image values. The six archived tokens from 276173.0 and 276321.0 decoded to the expected cat box. All 854 Keye-VL-1.5 checkpoint tensors were finite. Neither check measured CUDA model state.

[Keye-VL-1.5 inputs](../support/evidence/keye15-template-inputs-20261230.json) · Both backends reproduced the 754 prompt IDs from 276045.0 and 278096.0 with the original loader. The mask, grid and 1,714,608 FP32 image values matched offline. This check stops before the archived attention change takes effect.

[InternVL2.5 MPO inputs](../support/evidence/mpo1b-template-inputs-20261230.json) · Mapping the old model name to `internvl_chat` for the 1B image model reproduced both prompts from 274612.0 and 279267.0 offline. Both masks and all 3,010,560 image values matched after conversion to FP32. Neither input check changes CUDA counts.

<a id="mpo-image-audit-279267"></a>

`274612.0` → `279267.0`

[InternVL2.5 MPO image L2](../support/evidence/f-astra3-internvl25-mpo-image-profile-20261219.en.md) passed for the repaired image configuration. Both runs archived the exact upstream test file and passed 25 input checks, including the model type alias fix. Only the Jittor run retained its step script. The full Swift source tree remains unverified against the pinned version. The [archive review](../support/evidence/mpo-image-audit-279267.json) verified both original assertions, 637 parameters and 362 arrays per backend. All values in the arrays were finite and matched byte for byte, including 10,162,158 logits over 67 steps. Both decoded replies matched the assertions. At image step 28, token 100137 and EOS tied at 23.125. Both engines chose 100137 and stopped at step 38, when EOS led by 3.875. Training and performance do not apply to this inference check. No speed claim or change to pinned totals.

[Mini-InternVL 4B Phi-3](../support/evidence/phi3-eager-v2-279445.en.md) · CUDA v2 accepts the eager configuration. Only the native phase of the failed job was reused. `269091.0` → `279445.0` · [315743.0 / 315743.1](../support/evidence/phi3-buffers-315743.json)

<a id="ocr-aligner-review"></a>

[Archived OCR arrays](../support/evidence/ocr-archive.json) contain 74,150,400 GOT-OCR and 79,049,728 OvisOCR2 values per backend. All were finite and byte-identical. [Model state checks](../support/evidence/ocr-load-315536.json) matched all 471 parameters and 2 buffers for GOT-OCR (315536.0 / 315536.1) and 473 parameters and 3 buffers for OvisOCR2 (315538.0 / 315538.1). Each pair used one RTX 4090 on cscg-qh04 with Transformers 5.13.0. Names, types, shapes and SHA-256 digests of finite FP32 values matched. Jittor reported zero fallbacks. These load-only checks supplement the repaired profiles. The pinned configuration totals are unchanged.

[Streaming SFT probe 316524.0](../support/evidence/stream-prefix-316524.json) reused the step-16 Jittor adapter on one RTX 4090. The first 32 generated tokens contained no stop. The probe failed its all-BF16 storage check. All 21,504 sampled Q/V values matched an independent FP32 merge and matched the loaded weights after BF16 rounding. The full generation remains unverified.

[Streaming training inputs](../support/evidence/stream-training-inputs-314485.json) were reconstructed offline with native Transformers 4.56.2 and 5.13.0 and Jittor with 5.13.0. All three runs encoded the same first 128 examples, all from Alpaca. The loader opened 1,000 COCO images during preprocessing. None appeared in these examples. The first row matched both training logs. With 989 supervised tokens in the reconstructed first step, the logged accuracies correspond to 674 correct tokens on native and 40 on Jittor. The gap predates adapter merging. Historical logs do not establish the identity of every row. Both original Slurm failures remain recorded.

[Steps 316775.0 and 316780.0](../support/evidence/stream-first-316780.json) reused the respective step-16 checkpoints. All five input fields matched. Token embeddings matched after FP32 conversion. The first recorded output to differ in value was the visual patch projection. All three Jittor rotary frequency buffers were zero. Native IDs 32 and 785 tied at 20.25. Jittor ranked ID 151644 first. This comparison stopped before sampling and does not establish the cause of the divergence.

[Offline patch projection](../support/evidence/stream-patch-order-316780.json) reproduced the Jittor digest for all 1,766,400 outputs using the original weights and FP32 fused multiply-add in channel, depth, height and width order. Neither accumulation order tested with BF16 inputs reproduced the native digest. Generation remains unresolved.

[Qwen2-VL checkpoint checks](../support/evidence/qwen2-vl-base-checks-20261230.json) · All 730 initial Full Aligner parameter hashes matched the five source shards after FP32 conversion. Before image insertion, both streaming runs reproduced all 1,336,832 embedding values selected by the 373 prompt IDs. The six saved embedding and output-head rows from failed step 316524.0 also matched the source. These samples do not verify the full merged model.

[Step-16 LoRA updates](../support/evidence/stream-adapter-comparison-20261230.json) differed in all 196 language projections. The Frobenius norm of the difference divided by the native update norm was 1.490. This comparison covers only the adapter updates. Neither adapter targeted the visual projection. In the merged Jittor checkpoint, 131 visual parameters stored in FP32 matched the names of the Full Aligner precision differences. All three corrected frequency buffers from Full Aligner step 317239.0 matched the native streaming hashes. The effect on streaming inference remains unverified.

[Streaming rotary initialization](../support/evidence/stream-rotary-lifecycle-20261230.json) · Both adapters targeted the same 196 projections. In a two-module control, PyTorch created tensors on meta and initialized the rotary modules after replacing three buffers. Jittor created tensors on CPU and initialized the modules before replacement only. All three historical Jittor buffer digests in step 316780.0 matched zeros. The effect on generation remains unverified.

[Full and LoRA aligner logs](../support/evidence/align-first-sample.json) show first-step token accuracy of 50.68% on PyTorch and 4.063% on Jittor for both runs. A [read-only Full Aligner probe](../support/evidence/align-first-batch.json) recorded different first batches before the model ran. PyTorch received rows 34 and 26, Jittor rows 0 and 31. Steps 315641.0 and 315713.0 each ran one forward pass on one RTX 4090 without updating parameters. All 730 parameter digests matched after FP32 conversion. Storage types differed for 131 visual parameters and three rotary frequency buffers differed in value. The losses cannot be compared across different inputs. An [isolated Full Aligner sampler](../support/evidence/align-order-316395.json) reproduced all 19 batches for seeds 42 and 43 offline. Step 316395.0 on one RTX 4090 matched all ten first-batch fields and the token embedding output of 315641.0. The first observed difference was the visual patch input, BF16 on PyTorch and FP32 on Jittor. The losses were 0.571305 and 1.794521. Neither run updated parameters. [Step 316578.0](../support/evidence/align-cast-316578.json) found a BF16 patch weight on disk but FP32 both before and after assignment in the loader. The BF16 projection matched. With 131 visual parameters aligned in memory, the first visual block still differed at its output. Loss was 1.808219 with zero updates. [Step 317239.0](../support/evidence/align-frequency-317239.json) restored the three zero rotary frequency buffers in memory for Full Aligner. All 148 FP32 values matched the native reference. With the same ten input fields and no updates, loss fell to 0.575342 versus 0.571305 on PyTorch. The first visual block still differed. Both controls remain at L1.

[Vision training failures](../support/evidence/freeze-vit-325009.json) · Neither Jittor run with one data worker completed the first step. Single-GPU LoRA 324811.0 and dual-GPU full training 325009.0 crashed during checkpoint RNG capture while another thread prepared position IDs. With serial loading, LoRA exhausted memory on one GPU (324862.0). On two GPUs the rotary concatenation tried to write a cuda:1 value into a cuda:0 destination (324976.0). Before full training, all 385 trainable tensor names and element counts matched PyTorch. Both language frequency buffers matched FP32 zeros. None of the 20 visual frequencies fell in (0, 1]. The traces do not establish the cause of the crashes.

[Full Aligner label counts](../support/evidence/align-label-counts-315641.json) were reconstructed offline with the training template for all 38 examples. The first four issued microbatches shared two of eight examples. They contained 146 supervised tokens on native (315641.0) and 1,280 on Jittor (315713.0). Only the first microbatch ran forward, with 30 and 449 supervised tokens respectively. Its label hashes matched the reconstruction on both sides. Steps 316395.0, 316578.0 and 317239.0 matched the native order for all four issued microbatches and the native labels for the first. These probes do not measure a full optimizer step.

[Full and LoRA Aligner metric windows](../support/evidence/align-window-314575.json) · In the offline reconstruction, the last update used no images on native and four on Jittor. Both native runs logged zero final gradient norm. The final training accuracy covers steps 2–5. On the same 26 reconstructed evaluation labels, the rounded accuracies imply 15 correct on native for each run, 3 on Jittor Full and 4 on Jittor LoRA. These are inferred counts for the earlier runs. See the matched LoRA comparison below.

[LoRA aligner on matched batches](../support/evidence/cuda-unit-326553.en.md) · 326472.0 and 326553.0 matched all 19 training and two evaluation batches after restoring 131 frozen vision parameters to BF16. Gradients and weights were within tolerance. Both runs reached 57.69% evaluation token accuracy on one RTX 4090 each. AdamW replay on 327048.0 reproduced all five weight updates exactly on each backend. Both moments matched within tolerance.

[Full Aligner loss reconstruction](../support/evidence/align-loss-grid-317239.json) used the first 30 labels and the 146-label accumulation group. With FP32 division and rescaling, only one FP32 sum reproduces the native loss in 315641.0 (83.410469 before scaling). Rounding that sum to BF16 gives 83.5 and a loss of 0.571918. The loss in 317239.0 (0.575342) requires 84 under the same BF16 sum hypothesis. Final rounding alone cannot explain the gap. This calculation does not identify the executed kernel or change acceptance.

[GOT-OCR HF CUDA v2](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.en.md) · The recorded Transformers 5.13.0 configuration passed the original 200-character assertion and L2. `279410.0` → `280049.0`

[GOT-OCR input comparison](../support/evidence/got-ocr-inputs-275719.json) · Swift `ff512877` with Transformers 5.13.0 reproduced all 289 prompt IDs and identical 3,145,728 FP32 pixel values on both backends offline. The 4.56.2 slow processor reproduced the BF16 input of 275774.0. Between 275774.0 and 275834.0, 9,388 pixel values changed across the same 1,808 tiles that changed at the first vision block input. With identical pixels in 275834.0 and 279410.0, projection outputs differed at 476 elements, one outside tolerance. The repaired 280049.0 matched 279410.0 exactly at projection. No new CUDA pass.

[OvisOCR2 inputs](../support/evidence/ovisocr2-template-inputs-20261230.json) · With Swift `ff512877`, both processors reproduced the 933 prompt IDs recorded in 280243.0 and 280810.0. All 4,952,064 FP32 image values matched between the offline runs. Both decoders reproduced the 480-character assertion from the saved IDs and first matched the template stop condition at token 226. The archived CUDA results remain specific to the repaired configuration.

[OvisOCR2 L2](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.en.md) passed under CUDA v2 for the recorded configuration · `280243.0` → `280810.0`. All 24 language layer outputs and 226 logits arrays matched exactly.

<a id="qwen-vl-replay"></a>

On one RTX 4090, 283298.0 replayed blocks 2–32 and the merger from native block 1 outputs. All final vision features matched for [Qwen2.5-VL-3B](../support/evidence/g-astra2-qwen2-5-vl-20261218.en.md) and [Qwen2-VL-2B](../support/evidence/g-astra2-qwen2-vl-20261218.en.md). In continuous Qwen2-VL inference, 283400.0 also matched the answer and all 76 argmax IDs from 282514.0. Across the vocabulary, 3,077,918 scores exceeded tolerance. Qwen2.5-VL run 286090.0 matched the answer and all 65 argmax IDs from 282539.0, with 4,972,256 scores outside tolerance. In isolated first-layer replay 283551.0, passing verified alignment attributes to Triton eliminated one RMSNorm and eight QKV differences for Qwen2-VL. Continuous probes 286500.0 and 286501.0 matched native visual features and prefill scores. Both replies diverged during decoding. With four warps, checked alignment and specialized reduction strides, both models reached fixed-request L2. Swift and pipeline matched all 19,751,680 scores for Qwen2.5-VL and 23,094,272 for Qwen2-VL. Same-GPU steps 286997.0 and 286945.0 reproduced all replies but exceeded the 3× latency limit for L4.

<a id="deepseek-vl-response"></a>

[DeepSeek-VL](../support/evidence/g-astra2-deepseek-vl-20261218.en.md) returned the same 298 characters in 278161.0 and 278162.0. Vision features differed in that run. With fixes, isolated replay 283191.0 matched the encoder and projector outputs from 278161.0 byte for byte. Native 283262.0 and candidate 283669.0 matched all 171 TurboMind imports and 6,656,000 scores. L2 covers one image request. With corrected FP16 LayerNorm and automatic replay disabled, 286315.0 matched all 14 replies. [L4 review](../support/evidence/g-astra2-deepseek-vl-l4-20261221.en.md) verified latency and sampled memory ratios of 1.035 and 1.027 after correcting a CSV header parsing error.

<a id="gsm8k-paired"></a>

[Training evaluation 327085.0](../support/evidence/train-eval-327085.json) completed 20 updates with zero fallbacks. At the four GSM8K evaluations, the candidate scored 0, 1, 3 and 2 out of ten. Native 260806.0 scored 1, 2, 3 and 4. Quality differences remain open.
[GSM8K evaluations](../support/evidence/a-operator-localization-20261212.en.md#gsm8k-paired) at updates 5, 10, 15 and 20 of 260806.0 and 260840.0 matched on 13 of 40 extracted answers and two full responses. Training L2 remains open.

<a id="gptq-attention-replay"></a>

[GPTQ block 1](../support/evidence/a-gptq-block1-270496-20261216.en.md) replay 270629.0 matched on Q, K and V. Reconstructing the mask in 278994.0 and 279110.0 reproduced both archived outputs, including the single difference in 61,440 FP16 values. All three equivalent masks in 280476.0 retained that difference, as did cuDNN 9.19 in 280658.0. Native cuDNN in 281277.0 matched all candidate attention values. Ordered FP16 RMSNorm in 281331.0 matched block 1, but 3,891 last-position scores exceeded tolerance. After the SiLU repair, 281380.0 matched all 36 decoder outputs and 151,936 last-position scores for configured CUDA L2.

<a id="dpo-frozen"></a>

[DPO adapter checks](../support/evidence/a-dpo-minimal-original-20261208.md#dpo-frozen) used native arrays saved before timeout in 278360.0 and candidate step 278390.0. All 303,872 logits matched across backends with each adapter held fixed. With matching inputs and initial trainable values, steps 278559.0 and 278562.0 differed on all 168 first-step LoRA B gradient tensors. Step 278682.0 matched all 1,966,080 zero-gradient LoRA A decay values after repair. With reduced-precision BF16 reduction disabled on both sides, 278738.0 matched all first-layer Q, K and V projection values with bias. In the two-step replay 278832.0, relative gradient errors were 4.69% and 6.40%. 281017.0 and 281031.0 isolated attention backend differences. Native cuDNN replay 281034.0 still had gradient errors of 4.58% and 6.24%. Explicit cuBLAS replay 281202.0 reduced the first error to 1.41%, with 6.23% on the second step. Native bias reduction control 281290.0 yielded 1.44% and 6.06%. Math SDPA replay 281571.0 / 281575.0 reduced these to 1.35% and 5.10%, with 687 and 22,680 gradient values outside tolerance. In 284336.0 the first-batch log probabilities matched exactly. The two gradient counts changed to 255 and 52,674. The last-block replay reduced mismatches across seven LoRA B weight gradients from 98 to zero (284801.0 to 285058.0). Step 286486.0 matched all 16 last-block observations and all 12 attention tensors after changing the repeated-head gradient reduction. Steps 281571.0 and 286553.0 matched all 8,798,208 gradient values across two controlled steps with math attention. Step 287260.0 matched all 180 fixed-prefix score vectors with separate K/V bias and expanded grouped heads. Step 287294.0 retained that match with grouped heads handled by the framework. [Step 290651.0](../support/evidence/a-dpo-full-bias-20261223.md) also matched all 180 score vectors with the original K/V linear calls. Step 291440.0 reproduced both parameter updates and all 672 final moment tensors exactly from archived candidate gradients. With the verified second update, 291509.0 matched all 180 native fixed-prefix score vectors. Official training L2 remains open.

[Llama 3.1](../support/evidence/a-llama3-20261218.en.md) matched all 40,015,872 scores in 280643.0. 280869.0 matched all 312 sampled IDs given fixed probabilities. 280892.0 independently matched all sampled IDs and active scores. Full acceptance covers the two dated prompts.

<a id="qwen2-prefix-scores"></a>

[Qwen2-7B](../support/evidence/g-dataset-stream-20261217.en.md) matched all 1,520,640 scores at ten reconstructed divergence points in 280540.0. 280596.0 and 280619.0 matched all 430,189,056 scores on ten frozen cached trajectories with a shared RoPE buffer. 280874.0 and 280890.0 independently generated all 2,999 matching IDs on these ten prompts with a shared RoPE buffer. Full acceptance covers this configuration. Historical sampling remains unverified.

<a id="glm41-image-329914"></a>

[GLM-4.1V image templates](../support/evidence/glm41-image-329914.en.md) · CUDA L1 passed for the adapted image configuration. Steps 314982.0 and 329914.0 each matched Swift and Jinja on one RTX 4090. Both described the kitten and four sheep. The earlier quality failure in 329760.0 remains recorded.

<a id="gemma3n-audio-scores"></a>

[Gemma 3n E4B audio templates](../support/evidence/gemma3n-audio-324916.en.md) · CUDA L1 accepted. Steps 283176.0 and 324916.0 matched all four replies. The independent L2 check failed on 4,185,208 of 11,545,600 scores per template.

[Gemma 3n E4B audio](../support/evidence/a-gemma3n-20261218.en.md) steps 283176.0 and 284036.0 matched all 1,676 parameters and 186 buffers. Each backend passed the template equality assertion. Both templates diverged across backends at token 8. Step 294471.0 matched all four inputs to layer 0 in an isolated AltUp replay. CUDA L2 remains open.

<a id="keye-video-scores"></a>

[Keye video](../support/evidence/a-keye-vl-1-5-20261219.en.md) · CUDA v2 accepts the original 200-character assertion for `test_keye_vl_1_5` on Transformers 4.52.4. PyTorch 280731.0 and Jittor 280791.0 each used two RTX 4090 GPUs. All 854 parameters, 39 buffers and four generation inputs matched. Both runs produced finite scores and Jittor recorded zero fallbacks. The test does not assert full replies or scores. The separate L2 check failed on 2,469,520 of 9,116,160 scores with shared inputs. Token 60 differed. Training, recovery and performance do not apply.

<a id="merge-training"></a>

[LoRA merge training](../support/evidence/b-lora-merge-unobserved-state-20261211.en.md) compared 280799.0 and 280803.0. After matching initial weights and both batches, relative gradient errors were 2.46% and 5.15%. Zero masks differed at four and six entries. A later controlled replay (285026.0) matched the first loss and all 336 gradient tensors exactly. [Step 290211.0](../support/evidence/a-merge-optimizer-20261222.md) matched both updates and all 672 moment tensors with archived gradients. Step 290243.0 matched both losses during consecutive training and all gradient, parameter and moment comparisons met tolerance with matching zero positions. Step 291267.0 matched all 290 merged tensors within tolerance and reproduced the saved response. Step 291451.0 matched all 23,550,080 scores across 155 generated tokens. Step 291729.0 restored all 672 AdamW moments on CUDA from a reconstructed checkpoint. Recovery from the original candidate checkpoint remains unverified.

<a id="classification-adapters"></a>

All adapter tensors differed at four shared saved steps for [Qwen2.5](../support/evidence/a-cls-llm-prefetch-fixed-20261209.en.md) and two for [InternVL2](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.en.md). With shared initial values, 280332.0 and 280428.0 measured 5.67% and 2.28% relative gradient error on the first InternVL2 microbatch. Step 283872.0 matched the native loss and score-head gradients, with 1,182 LoRA B values still outside tolerance. Step 284394.0 matched the native frozen QKV outputs and input gradients in an isolated recomputation probe. Step 284802.0 failed the pre-fix replay assertion. Against native gradients, all 4,400,896 values met tolerance and zero positions matched. [InternVL2 replay](../support/evidence/a-classification-replay-20261221.md) 286942.0 matched the loss, 70 intermediate tensors and all 4,400,896 gradient values exactly before the first update. Step 287166.0 matched all four accumulated gradients exactly. Parameters and both moments met tolerance after one update. Step 287245.0 replayed the clipped gradients from 287221.0 and matched all parameters and moments exactly. Steps 283806.0 and 283870.0 matched the first Qwen2.5 classification loss and all gradient zero positions. All 9,235,456 gradient values met tolerance. In a controlled Qwen2.5 replay, 291711.0 matched all four accumulated gradients, the first parameter update and both AdamW moments exactly. Step 294459.0 matched all 67 accumulated LoRA B gradients in isolated layer replays of microbatches 18 and 19. After restoring microbatch 18, step 294597.0 matched both losses and all 393 accumulated gradients per microbatch at 19 and 20. Step 292531.0 matched all 23 observations in the isolated InternVL2 attention replay for microbatch 30. Step 292553.0 matched the losses and accumulated gradients on microbatches 30–32. Step 292668.0 also matched microbatches 33–40 in two segments initialized from native parameters. Step 292726.0 separately matched parameters and both moments after updates 9 and 10 using archived native gradients. Training L2 remains open.

<a id="embedding-inputs"></a>

[Embedding input check](../support/evidence/a-embedding-candidate-original-269015-20261216.en.md) 279388.0 matched all 392 initial LoRA tensors and all 437 ordered microbatches. Steps 279431.0 and 279577.0 found a 3.11% gradient difference after four microbatches. Step 284337.0 first diverged at block 0. Step 286320.0 matched all 28 block outputs on the first microbatch. The subsequent isolated replay 286555.0 matched 16,384 normalized values and their input gradients. [Step 287213.0](../support/evidence/a-embedding-attention-replay-20261221.md) matched InfoNCE loss and all 8,192 input gradients. Step 287234.0 matched all four losses and 392 accumulated gradients per microbatch before the first update. Step 292388.0 matched eight arrays in the isolated normalization replay on microbatch 38. Step 292488.0 matched losses and accumulated gradients on microbatches 38–40. Training L2 remains open. [ModernBERT](../support/evidence/a-modernbert-original-269473-20261216.en.md) 279426.0 matched the five archived input hashes and 137 of 138 initial parameters. Step 279641.0 verified corrected truncation bounds, while the classifier hash still differed. Even with shared initial values, all 138 gradients differed at 279905.0. After the LayerNorm fix, classifier output error dropped from 86.45% to 0.24% at 280024.0. Step 280053.0 reduced the gradient error to 0.56% with six zero mismatches. Step 280164.0 verified FP32 residual arithmetic but classifier error rose to 0.35%. Step 280253.0 measured 0.52% gradient error and nine zero mismatches. Step 284347.0 matched all 11 classifier replay checks exactly. Step 292430.0 matched all 82,944 values in the isolated layer 0 MLP LayerNorm replay with gradients disabled. Step 292504.0 matched 224 encoder observations against controlled cuDNN, with six head differences. Step 292590.0 matched all 1,536 head inputs in an isolated pooling replay. In step 292802.0 all six head observations matched for each of two saved inputs. Step 294303.0 replayed the head with the native output gradient and matched the input gradient and four parameter gradients exactly. [Step 286948.0](../support/evidence/a-classification-replay-20261221.md) matched embedding normalization and the first QKV projection. The first difference was at the attention output projection input. [Step 287192.0](../support/evidence/a-embedding-attention-replay-20261221.md) isolated five differences in 82,944 attention outputs. Training L2 remains open.

[ZeRO-3 step 294286.0](../support/evidence/a-resume-only-model-20261218.en.md) matched all 168 dropout RNG ranges between forward and recomputation. The first loss still differed from native.

<a id="regression-checkpoints"></a>

Steps 279294.0 and 279296.0 matched the 25-step schedules for [text](../support/evidence/e-reg-llm-20261217.en.md) and [multimodal regression](../support/evidence/e-reg-mllm-20261217.en.md). All 392 LoRA tensors differed in each comparison. Steps 279320.0 and 279380.0 matched both first batches and found initial differences in LoRA A and the score heads. With shared initial values, 279435.0 measured relative gradient errors of 2.74% and 1.29%. Against 283776.0, steps 283821.0 and 283823.0 matched both first-batch losses and all gradient zero positions. Text regression had no out-of-tolerance gradients and multimodal regression had 238 out-of-tolerance values. After the RMSNorm change, 285391.0 matched the final two layers of multimodal regression but had 283 out-of-tolerance values overall. [Controlled checks](../support/evidence/a-regression-update-adjoint-20261222.md) matched the text optimizer update on archived gradients (290234.0) and seven multimodal backward observations (290224.0). Step 290348.0 reduced the first multimodal batch to nine differing gradient values, all within tolerance, with matching zero positions. Step 291264.0 matched the isolated K projection gradient with saved inputs. With ordered head reduction, 291482.0 matched both the K projection gradient and the LoRA B gradient on saved inputs. Step 292492.0 matched the fourth AdamW update in both isolated regression replays after restoring moment dtypes. Step 290749.0 still had 56 gradient zero mismatches at microbatch eight. Text regression replay 291300.0 matched all 14 observations across two microbatches with fixed native gradients at the QKV outputs. In 291481.0, three K projection gradient values differed across the two microbatches. Training L2 remains open.

<a id="reward-gkd-checkpoints"></a>

The archived [reward model](../support/evidence/a-ppo-rm-20261218.en.md) and [multi-turn GKD](../support/evidence/a-gkd-multi-turn-20261219.en.md) adapters had relative errors of 2.31% at step 13 and 7.11% at step 99 respectively. With the same native step-13 adapter merged, both runtimes scored one 253-token reward input at 3.65625. In a controlled overflow test, the repaired AdamW skip signals matched across 13 attempts in both modes. Step 292436.0 matched the reward model scheduler at three checkpoints, with 56,619 adapter values still outside tolerance at step 13. Step 294453.0 matched the layer 0 RMSNorm output and input gradient under a fixed upstream gradient. Training L2 remains open.

[Six SFT training comparisons](../support/evidence/sft-training-metrics-20261230.json) cover AWQ, BNB, HQQ, GPTQ, `test_llm_transformers_4_33` and prediction with generation. Each pair used the same model revision and training length. All 34 logged learning rates matched. Loss and gradient norm differed at every recorded point, starting at step 1. Each run used one RTX 4090. Only the GPTQ pair used the same physical card. Four native runs were checkpoint controls and two ran pytest. Candidate 275414.0 passed pytest but the wrapper exited with code 124. Matching printed examples do not establish batch order or initialization. These comparisons use the precision of the logs and leave acceptance levels unchanged.


[AWQ LoRA updates](../support/evidence/awq-adapter-deltas-20261230.json) · At step 25, the relative error was 2.80% for the concatenated A and B factors and 31.46% for the weight update `4 × BA`. Across five checkpoint pairs, `gate_proj` and `up_proj` accounted for about 78% of the squared update error. The first saved pair was at step 5, so the comparison cannot identify where training first diverged.

[BNB batch shapes](../support/evidence/bnb-padded-rows-20261230.json) · At all 11 training and evaluation log entries in Jittor step 275501.0, the first appearances of padded row counts matched the offline replay for both projection widths. Each width had 88 training shapes and one evaluation shape. Repeated shapes, sample identity and gradients remain unverified.

[Qwen-7B-Chat input replay](../support/evidence/qwen7-tokenizer-replay-20261230.json) · The original QWenTokenizer and Qwen2 produced identical input ID and label digests for 198 training and two validation examples. All 89 distinct padded row counts first appeared in the same order as in Jittor step 276986.0. Both historical runs used Transformers 4.56.2. The logs cannot confirm the identity of every batch, and first-step losses differed.

[SFT token counts](../support/evidence/sft-label-windows-20261230.json) from an offline Qwen2 replay are consistent with 88 printed training accuracies across seven tests. For five tests with 25 training steps each, 12 of 25 paired evaluations imply equal numbers of correct tokens out of 205. All 25 validation losses differ. The replay cannot establish historical batch order or prediction equality. Acceptance levels are unchanged.


[Generation evaluation during SFT](../support/evidence/sft-prediction-evaluation-20261230.json) compares native control 279225.0 with candidate 275414.0. Both selected step 5 by ROUGE-L and neither reloaded the best checkpoint at the end. At steps 5, 10 and 15, respectively 2, 3 and 4 of four replies matched. All four reported scores matched at step 15 despite differences in 392 adapter tensors. At step 17 all four scores differed again (ROUGE-L 50.716973 vs 51.608008). Only aggregate scores were compared at step 17. Candidate replies and final weights remain unverified. The outer exit code remains 124.


<a id="quantized-adapter-logits"></a>

[AWQ](../support/evidence/a-awq-20261218.en.md) and [GPTQ](../support/evidence/a-gptq-20261218.en.md) checks in 278691.0 and 278692.0 reused step-25 adapters. Both matched the native top token. Maximum absolute logit differences were 0.06934 and 0.02734 respectively. Both remain at L1. With FlashAttention 2, AWQ 283047.0 (split_k_iters=1) and GPTQ 283045.0 each matched all 152,064 native final-position logits for one fixed prompt. Training parity remains open. Step 279236.0 matched the AWQ 25-step schedule with 2.80% final adapter relative error. Steps 279227.0 and 279229.0 matched the 25-step schedules for [BNB](../support/evidence/a-bnb-20261218.en.md) and [HQQ](../support/evidence/a-hqq-20261218.en.md). Final adapter relative errors were 2.80% and 3.27%.

<a id="arc-predictions"></a>

[ARC evaluation](../support/evidence/a-arc-20261219.en.md) completed on one RTX 4090 in 278283.0. Both backends scored 6/10 on each subset. Extracted answers matched on 19 of 20 questions. Full acceptance includes fixed-order CUDA L2 in 280968.0 and 280971.0 with identical scores and predictions, 6/10 Easy and 5/10 Challenge.
[RealWorldQA inputs](../support/evidence/realworldqa-inputs-20261230.json) · Offline checks reproduced the same grids and all 82,536,384 FP32 pixel values across ten images in both environments. Omitting the second JPEG encoding changed nine images. The archived service counted 84 generated tokens per side. Retokenizing the replies yields 74 and cannot recover the original token IDs.


<a id="realworldqa-ten"></a>

[RealWorldQA quality check](../support/evidence/g-astra2-realworldqa-20261220.en.md) on one RTX 4090 in 280202.0 received all ten responses before scoring. The candidate matched the native aggregate at 7/10. The earlier 0/10 in 254758.0 stands. Native step 284026.0 matched all ten predictions and scores from 280202.0. Numerical CUDA L2 remains open.

[Official pytest 324847.0](../support/evidence/realworldqa-pytest-324847.json) passed on one RTX 4090 with the same adapted Swift profile and a 1,200-second loopback timeout. All ten responses arrived before scoring. Predictions and scores matched native 284026.0 item by item (7/10). The parent and server at shutdown each recorded zero fallbacks. A semaphore cleanup warning followed shutdown. Native pytest 250619.0 also scored 7/10. The original ten-item task is accepted with backend-specific imports and Qwen generation position handling. Training and performance do not apply. No tensor-level L2 claim.

[ChatGLM4 layer 0](../support/evidence/g-astra2-chatglm4-qkv-293490.json) · Ordered reduction in 293074.0 and CUDA rsqrtf in 293095.0 matched all 741,888 first-layer QKV values with fused bias. Segmented attention and layer output matched bit for bit in 293453.0 and 293490.0. Full L2 remains open.

<a id="omni-text-component"></a>

[Component replay](../support/evidence/b-astra2-omni-text-20261220.en.md) · Segmented Qwen2.5-Omni replay matched the native logits for nine text predictions and 25 image predictions. Standalone CUDA kernels matched all 12 filter coefficients, 64 inverse frequencies and 12 diagnostic sums under default initialization. In 292863.0, Jittor CUDA tensors with external initialization matched the native filter, inverse frequencies, mixed sums and full FP32 and BF16 position tables. In 292886.0, blockwise reads matched both archived weight digests for the output head and token embeddings. [Official L2](../support/evidence/b-omni-vision-313090.en.md) passed in 313090.0 with all 68 prediction vectors identical.

<a id="sft-paired-logits"></a>

[SFT resume and template](../support/evidence/a-sft-originals-20261208.md) passed both shared-weight inference comparisons in 278277.0 on one RTX 4090. Each comparison matched all 151,936 last-position logits. With the native CUDA offset restored, 292458.0 matched all 144 forward observations on the first resumed microbatch. Step 279026.0 matched the native CUDA RNG offsets across four template microbatches. Relative gradient error fell from 24.06% to 2.95%, with 980 zero-mask mismatches. Steps 281320.0 and 281322.0 reduced these to 1.18% and 905 positions. Step 283220.0 matched the native output and input gradient exactly when replaying the frozen output layer on a sliced sequence. On the first microbatch, 283316.0 matched all six LoRA B tensors for layer 23 up_proj and q_proj. Training L2 remains open.

<a id="sft-state-readback"></a>

Step 278321.0 reloaded [epoch](../support/evidence/a-epoch-20261218.en.md) and [eval_strategy](../support/evidence/a-eval-strategy-20261218.en.md) adapters in separate processes. Generated length or wording changed. With Transformers 4.56.2, steps 279186.0 and 279188.0 matched the candidate step counts of 39 and 25, with final adapter relative errors of 3.56% and 2.98%. Steps 278353.0 and 278355.0 restored AdamW states from three [predict_with_generate](../support/evidence/a-predict-with-generate-20261218.en.md) checkpoints and one [Liger](../support/evidence/a-liger-sft-20261218.en.md) checkpoint, respectively. Each check used one RTX 4090. Full training resume remains untested. Liger replay 291564.0 matched all 39 native score vectors using the same adapter and fixed prefix. In step 292841.0 all 39 draws and 40 RNG states matched on a shared probability matrix. [Liger generation](../support/evidence/cuda-unit-320155.en.md) matched all 40 tokens and the first 39 score vectors in 320043.0. The repaired final vector matched in prefix replay 320155.0. Step 279225.0 matched 9 of 12 generated responses across steps 5, 10 and 15, including all four at step 15.

<a id="guard-logits"></a>

[Qwen3Guard](../support/evidence/a-qwen3guard-splitkv-20261219.en.md) passed L2 in 278107.0 on one RTX 4090 with the repaired configuration. All 151,936 last-token logits matched 241899.0 bit for bit. Earlier L1 and limited L4 records stand separately. Pinned counts are unchanged.

[YuFeng-XGuard](../support/evidence/a-yufeng-same-card-20261220.en.md) passed the original same-card L2 comparison in 280946.0. All 151,936 last-token logits matched 241928.0 exactly. The repaired profile leaves the pinned counts unchanged.

<a id="ovisocr2-vision"></a>

[OvisOCR2](../support/evidence/f-astra3-ovisocr2-profile-20261220.en.md) passed the full-text assertion in 280211.0. All 29 visual checkpoints matched. First-step logits exceeded tolerance. L1 counts once.

<a id="got-ocr-supplement"></a>

[GOT-OCR HF](../support/evidence/f-astra3-got-ocr-profile-20261218.en.md) passed the original 200-character check in 275774.0 and 275834.0. 279410.0 and 279411.0 passed the same check. All 128 top tokens matched. Layer 2 exceeded tolerance in 279411.0. In 279738.0 all 12 vision layers matched exactly, while 126 steps exceeded logits tolerance. L1 counts once.

### Pinned test records

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU / host | 100 selected original nodes | Partially verified | [Original execution summaries](#execution-results) | Other official nodes |
| NVIDIA / CUDA | 290 selected L1 nodes | Partially verified | [Original execution summaries](#execution-results) | Other official nodes and current default pins |
| AMD / ROCm | — | Unverified | — | No selected nodes |
| Ascend | — | Unverified | — | No selected nodes |

| Test scope | Selected nodes | Device record |
|---|---:|---|
| `tests/general/test_data_preprocess.py`<br>[Jittor data-preprocess7-candidate-v1-official · 7/0/0](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit · 7/0/0](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official · 4/0/0](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit · 4/0/0](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official · 3/0/0](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit · 3/0/0](#execution-provider-messages-host3-native-v1-junit) | 14 | CPU / host |
| `tests/general/test_data_preprocess.py`<br>Pending | 1 | NVIDIA / CUDA |
| `tests/infer/test_infer_engine_limits.py`<br>[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle) | 3 | CPU / host |
| `tests/infer/test_transformers_engine.py`<br>[Jittor transformers-engine-candidate · 0/0/0 · collection error](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2 · 0/0/0 · collection error](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3 · 0/0/0 · collection error](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5 · 3/0/0](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle · 3/0/0](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2 · 3/0/0](#execution-transformers-engine-oracle-placement-v2) | 3 | NVIDIA / CUDA |
| `tests/llm/test_template.py`<br>`tests/llm/test_custom.py`<br>[PyTorch gptq-native-original · 1/0/0](#execution-gptq-native-original), [Jittor gptq-jittor-original · 1/0/0](#execution-gptq-jittor-original), [Jittor a-nemotron-supported-profile-original-262933 · 1/0/0](#execution-a-nemotron-supported-profile-original-262933) | 2 | NVIDIA / CUDA |
| `tests/test_align/test_template/test_llm.py`<br>[PyTorch a-math15b-original-torch-20261209 · 1/0/0](#execution-a-math15b-original-torch-20261209), [Jittor a-math15b-original-jittor-20261209 · 1/0/0](#execution-a-math15b-original-jittor-20261209), [PyTorch a-qwen3-4b-original-torch-20261210 · 1/0/0](#execution-a-qwen3-4b-original-torch-20261210), [Jittor a-qwen3-4b-original-jittor-20261210 · 1/0/0](#execution-a-qwen3-4b-original-jittor-20261210), [Jittor e-ernie-jittor-original-262373 · 1/0/0](#execution-e-ernie-jittor-original-262373), [PyTorch astra2-codegeex4-native-312408 · 1/0/0](#execution-astra2-codegeex4-native-312408), [Jittor astra2-codegeex4-candidate-312409 · 1/0/0](#execution-astra2-codegeex4-candidate-312409), [PyTorch astra2-gpt-oss-native-313435 · 1/0/0](#execution-astra2-gpt-oss-native-313435) | 3 | NVIDIA / CUDA |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-cpu4 · 4/0/0](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3 · 3/0/0](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu · 1/0/0](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5 · 4/1/0](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4 · 3/1/0](#execution-ray-gkd-oracle-scheduler-cpu4) | 7 | CPU / host |
| `tests/megatron/test_ray_gkd.py`<br>[Jittor ray-gkd-candidate-build-cuda · 1/0/0](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4 · 0/0/0](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda · 1/0/0](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4 · 4/0/0](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2 · 4/0/0](#execution-ray-gkd-oracle-cuda4-l2) | 5 | NVIDIA / CUDA |
| `tests/test_align/test_rlhf_loss.py`<br>[Jittor rlhf-loss-candidate · 4/0/0](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2 · 4/0/0](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle · 4/0/0](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2 · 4/0/0](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement · 3/0/0](#execution-rlhf-loss-oracle-placement) | 5 | NVIDIA / CUDA |
| `tests/train/test_pt.py`<br>`tests/train/test_rlsd_reweight.py`<br>`tests/train/test_sdar_loss.py`<br>`tests/train/test_sft.py`<br>`tests/train/test_vllm_importance_sampling_basic.py`<br>[Jittor full-sft-minimal-candidate-v1-official · 1/0/0](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit · 1/0/0](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate · 16/0/0](#execution-importance-candidate), [PyTorch importance-oracle · 16/0/0](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official · 1/0/0](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit · 1/0/0](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official · 0/1/0](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official · 1/0/0](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official · 1/0/0](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit · 0/1/0](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit · 0/1/0](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit · 1/0/0](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate · 7/0/0](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2 · 7/0/0](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle · 7/0/0](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2 · 7/0/0](#execution-rlsd-oracle-l2), [Jittor sdar-candidate · 9/0/0](#execution-sdar-candidate), [Jittor sdar-candidate-l2 · 8/1/0](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2 · 9/0/0](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle · 9/0/0](#execution-sdar-oracle), [PyTorch sdar-oracle-l2 · 9/0/0](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2 · 9/0/0](#execution-sdar-oracle-l2-v2), [Jittor a-sdar-two-returns-jittor-cuda-20261210 · 2/0/0](#execution-a-sdar-two-returns-jittor-cuda-20261210), [PyTorch a-sdar-three-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-torch-cuda-20261210), [Jittor a-sdar-three-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-jittor-cuda-20261210), [PyTorch a-sdar-beta-modes-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-torch-cuda-20261210), [Jittor a-sdar-beta-modes-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-jittor-cuda-20261210), [Jittor c-pt-original-matched-l2-258905 · 1/0/0](#execution-c-pt-original-matched-l2-258905), [Jittor c-sft-original-matched-l2-258905 · 1/0/0](#execution-c-sft-original-matched-l2-258905), [PyTorch astra3-pt-mllm-native-20261223 · 1/0/0](#execution-astra3-pt-mllm-native-20261223), [PyTorch astra3-streaming16-reused-train-20261223 · 1/0/0](#execution-astra3-streaming16-reused-train-20261223), [PyTorch astra2-moe-native-312933 · 1/0/0](#execution-astra2-moe-native-312933), [PyTorch astra2-streaming-native-ce128-313664 · 1/0/0](#execution-astra2-streaming-native-ce128-313664) | 34 | NVIDIA / CUDA |
| `tests/utils/test_assemble_teacher_topk_logprobs.py`<br>`tests/utils/test_max_reserved_memory.py`<br>`tests/utils/test_torch_utils.py`<br>[Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4 · 4/0/0](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4 · 4/0/0](#execution-ray-gkd-oracle-topk-cpu4), [Jittor c-find-sub-module-no-build-failure · 0/0/0](#execution-c-find-sub-module-no-build-failure), [PyTorch c-find-sub-module-native-cpu · 1/0/0](#execution-c-find-sub-module-native-cpu), [Jittor c-find-sub-module-jittor-cpu · 1/0/0](#execution-c-find-sub-module-jittor-cpu) | 8 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>`tests/utils/test_teacher_advantage.py`<br>`tests/utils/test_assemble_teacher_topk_logprobs.py`<br>[Jittor multi-teacher-candidate · 3/0/0](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2 · 3/0/0](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle · 3/0/0](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2 · 3/0/0](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate · 2/0/0](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle · 2/0/0](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2 · 2/0/0](#execution-teacher-advantage-oracle-l2), [PyTorch c-topk4-torch-cuda-20261208 · 4/0/0](#execution-c-topk4-torch-cuda-20261208), [Jittor c-topk4-jittor-cuda-20261208 · 4/0/0](#execution-c-topk4-jittor-cuda-20261208), [PyTorch c-streaming4-native-nccl2-261025 · 4/0/0](#execution-c-streaming4-native-nccl2-261025), [Jittor c-streaming4-candidate-nccl2-262370 · 4/0/0](#execution-c-streaming4-candidate-nccl2-262370) | 14 | NVIDIA / CUDA |
| `tests/tuners/test_swift_base.py`<br>[PyTorch c-swift-forward4-shared-init-torch-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-torch-cuda-20261208), [Jittor c-swift-forward4-shared-init-jittor-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-jittor-cuda-20261208) | 20 | NVIDIA / CUDA |
| `tests/test_align/test_cls.py`<br>[PyTorch b-cls-align-native-original-20261211 · 1/0/0](#execution-b-cls-align-native-original-20261211), [Jittor b-cls-align-jittor-original-20261211 · 1/0/0](#execution-b-cls-align-jittor-original-20261211) | 1 | NVIDIA / CUDA |
| `tests/utils/test_async_rewards.py`<br>`tests/utils/test_file_utils.py`<br>`tests/utils/test_hub_utils.py`<br>`tests/utils/test_io_utils.py`<br>[Jittor C host11 · 11/0/0](#unit-execution-c-host11) | 11 | CPU / host |
| `tests/utils/test_rewards.py`<br>[Jittor C rewards24 · 24/0/0](#unit-execution-c-rewards24) | 24 | CPU / host |
| `tests/utils/test_multi_teacher.py`<br>[Jittor C teacher24 · 20+4/0/0](#unit-execution-c-teacher24) | 24 | CPU / host |
| `tests/utils/test_split_str_parts_by.py`<br>[Jittor C split1 · 1/0/0](#unit-execution-c-split1) | 1 | CPU / host |
| `tests/tuners/test_peft.py`<br>`tests/tuners/test_swift_base.py`<br>[Jittor C tuner host5 · 5/0/0](#unit-execution-c-tuner-host5) | 5 | CPU / host |
| `tests/tuners/test_extra_state_dict.py`<br>`tests/tuners/test_swift_base.py`<br>[Jittor C tuner host3 · 3/0/0](#unit-execution-c-tuner-host3-20261205) | 3 | CPU / host |

[December 6 review and additional CUDA nodes](../support/evidence/unit-review-20261206.en.md)

<a id="host-test_dataset_info"></a>

[`tests/general/test_dataset.py::test_dataset_info`](../support/evidence/host-unit-303483.en.md) · 303483.0 · Host functional case accepted on both sides. No row equivalence or CUDA claim.

<a id="host-test_deepseek_v4_flash_thinking"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_thinking`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_reasoning_effort"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_reasoning_effort`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_generation_prompt"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_generation_prompt`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_chat_mode"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_chat_mode`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_tool_call"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_tool_call_keeps_history_thinking"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_tool_call_keeps_history_thinking`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_parallel_tool_calls"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_parallel_tool_calls`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v4_flash_is_text_only"></a>

[`tests/test_align/test_template/test_deepseek_v4_flash.py::test_deepseek_v4_flash_is_text_only`](../support/evidence/host-template-batch-1225.en.md) · host-b41a06ac46d7 · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v2_5"></a>

[`tests/test_align/test_template/test_template.py::test_deepseek_v2_5`](../support/evidence/host-template-batch-1225.en.md) · host-ac1391a6e63a · Host L1 passed. Native comparison pending.

<a id="host-test_qwen2_5_math_reward"></a>

[`tests/test_align/test_template/test_template.py::test_qwen2_5_math_reward`](../support/evidence/host-template-batch-1225.en.md) · host-ac1391a6e63a · Host L1 passed. Native comparison pending.

<a id="host-test_deepseek_v3_1"></a>

[`tests/test_align/test_template/test_template.py::test_deepseek_v3_1`](../support/evidence/host-template-batch-1225.en.md) · host-ac1391a6e63a · Host L1 passed. Native comparison pending.

<a id="host-test_preserve_thinking"></a>

[`tests/test_align/test_template/test_template.py::test_preserve_thinking`](../support/evidence/host-template-batch-1225.en.md) · host-3f8df5296984 · Host L1 passed. Native comparison pending.

<a id="host-test_modelscope_hub"></a>

[`tests/general/test_model.py::test_modelscope_hub`](../support/evidence/host-batch-c36d2322f149.en.md) · host-c36d2322f149 · Both backends loaded the processor. Host functional case accepted. No CUDA credit.

<a id="host-test_mllm"></a>

[`tests/general/test_template.py::test_mllm`](../support/evidence/host-batch-18ff22f1152a.en.md) · host-18ff22f1152a · Host L1 passed. Native comparison pending.

<a id="host-test_kto"></a>

[`tests/general/test_dataset.py::test_kto`](../support/evidence/host-batch-2660795de229.en.md) · host-2660795de229 · Host L1 passed. Native comparison pending.

<a id="host-test_cls"></a>

[`tests/general/test_dataset.py::test_cls`](../support/evidence/host-batch-2660795de229.en.md) · host-2660795de229 · Host L1 passed. Native comparison pending.

<a id="host-test_template"></a>

[`tests/general/test_template.py::test_template`](../support/evidence/host-batch-ec72f231844e.en.md) · host-ec72f231844e · Host L1 passed. Native comparison pending.

<a id="host-test_llm_dataset_map"></a>

[`tests/general/test_template.py::test_llm_dataset_map`](../support/evidence/host-batch-df65e72080f1.en.md) · host-df65e72080f1 · Host L1 passed. Native comparison pending.

- `tests/test_align/test_template/test_video.py::test_ovis2_5` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md#dec11-update)
- `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md#dec11-update)
- `tests/eval/test_eval.py::test_eval_mllm` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md#dec11-update)
- `tests/test_align/test_template/test_video.py::test_qwen2_vl` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md#dec10-efg)
- `tests/test_align/test_template/test_vision.py::test_florence` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/eval/test_eval.py::test_eval_native` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_zh` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_zh_parallel` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/test_align/test_template/test_agent.py::test_react_en` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/test_align/test_template/test_agent.py::test_react_zh` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/test_align/test_template/test_agent.py::test_toolbench` · [Reviewed evidence](../support/evidence/seven-group-unit-sync-20261209.en.md)
- `tests/eval/test_eval.py::test_eval_llm` · [Reviewed evidence](../docs/validation-b-eval-llm-original-cuda-20261208.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2` · [Reviewed evidence](../docs/validation-b-internvl2-original-cuda-20261208.en.md)
- `tests/test_align/test_template/test_tool.py::test_qwen2_5` · [Reviewed evidence](../docs/validation-b-qwen25-tool-original-cuda-20261208.en.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_vl` · [Reviewed evidence](../support/evidence/f-vision-cuda-20261209.en.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` · [Reviewed evidence](../support/evidence/f-vision-cuda-20261209.en.md)
- `tests/export/test_quant.py::test_bert` · [Reviewed evidence](../docs/validation-d-export-bert-gptq-original-20261205.md)
- `tests/export/test_quant.py::test_fp8` · [Reviewed evidence](../docs/validation-d-export-fp8-native-20261205.md)
- `tests/export/test_quant.py::test_reward_model` · [Reviewed evidence](../support/evidence/d-reward-original32768-frozen500-20261212.en.md)
- `tests/train/test_cls.py::test_llm` · [Reviewed evidence](../support/evidence/a-cls-llm-prefetch-fixed-20261209.md)
- `tests/train/test_sft.py::test_resume_from_checkpoint` · [Reviewed evidence](../support/evidence/a-sft-originals-20261208.md)
- `tests/train/test_sft.py::test_template` · [Reviewed evidence](../support/evidence/a-sft-originals-20261208.md)
- `tests/train/test_rlhf.py::test_dpo_minimal` · [Reviewed evidence](../support/evidence/a-dpo-minimal-original-20261208.md)
- `tests/infer/test_main.py::test_cli` · [Reviewed evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md)
- `tests/infer/test_mllm.py::test_stream` · [Reviewed evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md)
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection` · [Reviewed evidence](../support/evidence/c-swift-state-cuda-20261208.en.md)
- `tests/infer/test_mllm.py::test_infer` · [Reviewed evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md)
- `tests/infer/test_main.py::test_cli_jinja` · [Reviewed evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md)
- `tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_vit` · [Reviewed evidence](../support/evidence/c-extra-state-vit-cuda-20261208.en.md)
- `tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_injection_bf16` · [Reviewed evidence](../support/evidence/c-switching-l2-bf16-cuda-20261208.en.md)
- `tests/infer/test_infer.py::test_stream` · [Reviewed evidence](../support/evidence/d-original-gpu-six-20261209.en.md)
- `tests/infer/test_logprobs.py::test_infer` · [Reviewed evidence](../support/evidence/d-logprobs-original-cuda-20261209.en.md)
- `tests/infer/test_logprobs.py::test_stream` · [Reviewed evidence](../support/evidence/d-logprobs-original-cuda-20261209.en.md)
- `tests/infer/test_infer.py::test_infer` · [Reviewed evidence](../support/evidence/d-plain-full100-original-cuda-20261209.en.md)
- `tests/train/test_cls.py::test_mllm` · [Reviewed evidence](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md)
- `tests/infer/test_sglang.py::test_engine_stream` · [Reviewed evidence](../support/evidence/d-sglang-stream-original-cuda-20261209.en.md)
- `tests/infer/test_sglang.py::test_infer` · [Reviewed evidence](../support/evidence/d-sglang-pair-original-cuda-20261209.en.md)
- `tests/infer/test_sglang.py::test_engine` · [Reviewed evidence](../support/evidence/d-sglang-pair-original-cuda-20261209.en.md)
- `tests/export/test_quant.py::test_vlm_bnb_quant` · [Reviewed evidence](../support/evidence/d-vlm-nf4-original-cuda-20261209.en.md)
- `tests/infer/test_max_memory.py::test_max_memory` · [Reviewed evidence](../support/evidence/d-maxmemory-original-cuda-20261209.en.md)
- `tests/infer/test_sglang.py::test_eval` · [Reviewed evidence](../support/evidence/d-sglang-arc-original-cuda-20261209.en.md)
- `tests/export/test_quant.py::test_audio_quant` · [Reviewed evidence](../support/evidence/d-awq-original-cuda-20261210.en.md)
- `tests/export/test_quant.py::test_llm_quant` · [Reviewed evidence](../support/evidence/d-awq-original-cuda-20261210.en.md)
- `tests/export/test_quant.py::test_vlm_quant` · [Reviewed evidence](../support/evidence/d-vlm-awq-original-cuda-20261210.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` · [Reviewed evidence](../docs/validation-b-mini4b-phi3-l1-20261210.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo` · [Reviewed evidence](../support/evidence/b-internvl25-mpo-original-l1-20261210.en.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` · [Reviewed evidence](../support/evidence/b-omni-vision-original-l1-20261212.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` · [Reviewed evidence](../support/evidence/b-hf-original-consistency-l1-20261212.md)
- `tests/train/test_train_eval.py::test_train_eval_loop` · [Reviewed evidence](../support/evidence/a-operator-localization-20261212.en.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · [Reviewed evidence](../support/evidence/d-got-ocr-hf-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr` · [Reviewed evidence](../support/evidence/f-paddle-ocr-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_glm_edge_v` · [Reviewed evidence](../support/evidence/f-glm-edge-v-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr` · [Reviewed evidence](../support/evidence/f-got-ocr2p0-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_internvl2_5` · [Reviewed evidence](../support/evidence/f-internvl2p5-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_video.py::test_qwen3_vl` · [Reviewed evidence](../support/evidence/f-qwen3vl-video-original-cuda-20261213.md)
- `tests/test_align/test_template/test_audio.py::test_qwen3_asr` · [Reviewed evidence](../support/evidence/f-qwen3asr-audio-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_ovis_ocr2` · [Reviewed evidence](../support/evidence/d-ovisocr2-original-cuda-20261213.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_hf` · [Reviewed evidence](../support/evidence/b-internvl3-hf-original-l1-20261213.md)
- `tests/deploy/test_logprobs.py::test_pt` · [Reviewed evidence](../docs/validation-b-qwen2-7b-logprobs-original-l1-20261214.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2_5` · [Reviewed evidence](../support/evidence/f-ovis2p5-vision-original-cuda-20261216.md)
- `tests/eval/test_eval.py::test_eval_url` · [Reviewed evidence](../support/evidence/g-eval-url-ovis2-original-cuda-20261216.md#eval-url)
- `tests/test_align/test_vllm_vlm.py::test_ovis2` · [Reviewed evidence](../support/evidence/g-eval-url-ovis2-original-cuda-20261216.md#ovis2)
- `tests/infer/test_main.py::test_dataset` · [Reviewed evidence](../support/evidence/g-dataset-stream-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_hunyuan` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_en` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_qwen_en_parallel` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_hermes` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_chatglm4` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_glm4` · [Reviewed evidence](../support/evidence/g-agent-l1-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3_guard` · [Reviewed evidence](../support/evidence/a-guard-reviewed-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · [Reviewed evidence](../support/evidence/a-guard-reviewed-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_hunyuan` · [Reviewed evidence](../support/evidence/e-hunyuan4b-20261217.en.md)
- `tests/app/test_app.py::test_llm` · [Reviewed evidence](../support/evidence/g-app-llm-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_megrez` · [Reviewed evidence](../support/evidence/e-megrez-l1-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_yi_coder` · [Reviewed evidence](../support/evidence/e-astra3-yi-coder-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_glm_edge` · [Reviewed evidence](../support/evidence/e-astra3-glm-edge-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_minicpm5` · [Reviewed evidence](../support/evidence/e-astra3-minicpm5-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_phi4_mini` · [Reviewed evidence](../support/evidence/e-astra3-phi4-mini-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_prover_v2` · [Reviewed evidence](../support/evidence/e-prover-v2-l1-20261217.en.md)
- `tests/test_align/test_template/test_agent.py::test_youtu` · [Reviewed evidence](../support/evidence/g-youtu-20261217.en.md)
- `tests/app/test_app.py::test_mllm` · [Reviewed evidence](../support/evidence/g-app-mllm-20261217.en.md)
- `tests/app/test_app.py::test_audio` · [Reviewed evidence](../support/evidence/g-app-audio-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_yi` · [Reviewed evidence](../support/evidence/e-astra2-yi6b-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_youtu_llm` · [Reviewed evidence](../support/evidence/e-astra3-youtu-20261217.en.md)
- `tests/train/test_multilabel.py::test_reg_mllm` · [Reviewed evidence](../support/evidence/e-reg-mllm-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_internlm2` · [Reviewed evidence](../support/evidence/e-astra3-internlm2-20261217.en.md)
- `tests/test_align/test_template/test_llm.py::test_olmoe` · [Reviewed evidence](../support/evidence/e-astra2-olmoe-20261217.en.md)
- `tests/train/test_multilabel.py::test_reg_llm` · [Reviewed evidence](../support/evidence/e-reg-llm-20261217.en.md)
- `tests/deploy/test_logprobs.py::test_lmdeploy` · [Reviewed evidence](../support/evidence/a-lmdeploy-20261218.en.md)
- `tests/train/test_sft.py::test_llm_hqq` · [Reviewed evidence](../support/evidence/a-hqq-20261218.en.md)
- `tests/train/test_sft.py::test_predict_with_generate` · [Reviewed evidence](../support/evidence/a-predict-with-generate-20261218.en.md)
- `tests/train/test_sft.py::test_llm_bnb` · [Reviewed evidence](../support/evidence/a-bnb-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · [Reviewed evidence](../support/evidence/g-astra2-deepseek-vl-20261218.en.md)
- `tests/train/test_sft.py::test_llm_awq` · [Reviewed evidence](../support/evidence/a-awq-20261218.en.md)
- `tests/train/test_sft.py::test_eval_strategy` · [Reviewed evidence](../support/evidence/a-eval-strategy-20261218.en.md)
- `tests/train/test_sample.py::test_sampling` · [Reviewed evidence](../support/evidence/a-sampling-20261218.en.md)
- `tests/train/test_sft.py::test_epoch` · [Reviewed evidence](../support/evidence/a-epoch-20261218.en.md)
- `tests/train/test_sft.py::test_llm_gptq` · [Reviewed evidence](../support/evidence/a-gptq-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · [Reviewed evidence](../support/evidence/g-astra2-qwen2-vl-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · [Reviewed evidence](../support/evidence/g-astra2-internvl2-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · [Reviewed evidence](../support/evidence/g-astra2-qwen2-5-vl-20261218.en.md)
- `tests/test_align/test_template/test_audio.py::test_gemma3n` · [Reviewed evidence](../support/evidence/a-gemma3n-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv` · [Reviewed evidence](../support/evidence/a-minicpmv-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_mplug3` · [Reviewed evidence](../support/evidence/a-mplug3-20261218.en.md)
- `tests/train/test_sft.py::test_resume_only_model` · [Reviewed evidence](../support/evidence/a-resume-only-model-20261218.en.md)
- `tests/train/test_liger.py::test_sft` · [Reviewed evidence](../support/evidence/a-liger-sft-20261218.en.md)
- `tests/models/test_llm.py::test_llama3` · [Reviewed evidence](../support/evidence/a-llama3-20261218.en.md)
- `tests/train/test_ppo.py::test_rm` · [Reviewed evidence](../support/evidence/a-ppo-rm-20261218.en.md)
- `tests/train/test_sft.py::test_llm_transformers_4_33` · [Reviewed evidence](../support/evidence/a-llm-transformers-4-33-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_valley` · [Reviewed evidence](../support/evidence/a-valley-20261218.en.md)
- `tests/train/test_gkd.py::test_multi_turn` · [Reviewed evidence](../support/evidence/a-gkd-multi-turn-20261219.en.md)
- `tests/test_align/test_template/test_audio.py::test_midashenglm` · [Reviewed evidence](../support/evidence/a-midashenglm-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl_1_5` · [Reviewed evidence](../support/evidence/a-keye-vl-1-5-20261219.en.md)
- `tests/train/test_embedding.py::test_reranker` · [Reviewed evidence](../support/evidence/a-reranker-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_vl` · [Reviewed evidence](../support/evidence/a-qwen2-5-vl-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · [Reviewed evidence](../support/evidence/f-astra2-minicpmo-image-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · [Reviewed evidence](../support/evidence/f-astra2-minicpmv46-image-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · [Reviewed evidence](../support/evidence/f-astra2-minicpmv45-image-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv4_5` · [Reviewed evidence](../support/evidence/a-minicpmv4-5-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl` · [Reviewed evidence](../support/evidence/a-keye-vl-20261219.en.md)
- `tests/train/test_embedding.py::test_reranker2` · [Reviewed evidence](../support/evidence/a-reranker2-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_interns1` · [Reviewed evidence](../support/evidence/a-interns1-20261219.en.md)
- `tests/test_align/test_template/test_audio.py::test_qwen2_audio` · [Reviewed evidence](../support/evidence/a-qwen2-audio-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_omni` · [Reviewed evidence](../support/evidence/a-qwen2-5-omni-20261219.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · [Reviewed evidence](../support/evidence/g-astra2-internvl25-4b-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · [Reviewed evidence](../support/evidence/b-astra2-internvl3-9b-20261219.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · [Reviewed evidence](../support/evidence/a-astra2-qwen25-7b-1m-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · [Reviewed evidence](../support/evidence/b-astra2-ministral-instruct-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · [Reviewed evidence](../support/evidence/b-astra2-ministral-reasoning-20261220.en.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · [Reviewed evidence](../support/evidence/a-astra2-skywork-o1-20261221.en.md)
- `tests/test_align/test_vllm_vlm.py::test_deepseek_ocr` · [Reviewed evidence](../support/evidence/cuda-unit-300951.en.md)
<a id="paddle-316020"></a>

- `tests/test_align/test_vllm_vlm.py::test_paddleocr_vl` · [Reviewed evidence](../support/evidence/cuda-unit-301155.en.md) · Native control only, text differs `306565.0` · Probe 316013.0 / 316020.0 diverged at token 18. The candidate prefix check failed. In 316285.0 / 316278.0 the first visual difference was position interpolation. In 316452.0 embeddings matched and the first LayerNorm differed. In 317167.0 normalization and QKV matched. The first mismatch was the attention output. · [328022.0 / 327989.0](../support/evidence/paddle-matched-328022.json) matched all 27 tokens on vLLM 0.29.0. The maximum score difference was 0.21875. Both failed the older 30-token check. · [328155.0](../support/evidence/paddle-official-328155.json) passed the official request with limit 64. All 30 tokens and the stop matched 306565.0. Both responses omitted the cat. L1 only.
- `tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2` · [Reviewed evidence](../support/evidence/cuda-unit-304709.en.md)
- `tests/app/test_app.py::test_lora` · [Reviewed evidence](../support/evidence/cuda-unit-306572.en.md)
- `tests/deploy/test_logprobs.py::test_vllm_origin` · [Reviewed evidence](../support/evidence/cuda-unit-306856.en.md)
- `tests/deploy/test_logprobs.py::test_vllm` · [Reviewed evidence](../support/evidence/cuda-unit-306867.en.md)
- `tests/deploy/test_dataset.py::test_vllm` · [Reviewed evidence](../support/evidence/cuda-unit-306982.en.md)
- `tests/test_align/test_template/test_llm.py::test_llama` · [Reviewed evidence](../support/evidence/cuda-unit-311527.en.md)
- `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video` · [Reviewed evidence](../support/evidence/cuda-unit-312953.en.md)
- `tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl` · [Reviewed evidence](../support/evidence/cuda-unit-313798.en.md) · CUDA v2 image caption accepted on the recorded profile. 306934.0 and 313798.0 matched all 318 characters. 316639.0 matched 72 language block returns in prefill. 316714.0 matched all prefill scores and 15 tokens. First decode scores differed. 317529.0 matched 15 layer 0 measurements in a separate profile.
- `tests/test_align/test_template/test_vision.py::test_qwen_vl` · [Reviewed evidence](../support/evidence/cuda-unit-313979.en.md)
- `tests/train/test_freeze.py::test_full_aligner` · [Reviewed evidence](../support/evidence/cuda-unit-314548.en.md)
- `tests/train/test_freeze.py::test_lora_aligner` · [Reviewed evidence](../support/evidence/cuda-unit-314575.en.md)
- `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` · [Reviewed evidence](../support/evidence/cuda-unit-315202.en.md)
- `tests/test_align/test_template/test_audio.py::test_qwen_audio` · [Reviewed evidence](../support/evidence/cuda-unit-318643.en.md)
- `tests/deploy/test_dataset.py::test_lmdeploy` · [Reviewed evidence](../support/evidence/cuda-unit-318900.en.md)
- `tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol` · [Reviewed evidence](../support/evidence/cuda-unit-318883.en.md)
- `tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · [Reviewed evidence](../support/evidence/a-r1-tool-profile-313336.en.md)
- `tests/test_align/test_template/test_llm.py::test_gemma3` · [Reviewed evidence](../support/evidence/f-astra3-gemma3-llm-profile-20261219.en.md)
- `tests/test_align/test_template/test_llm.py::test_gpt_oss` · [Reviewed evidence](../support/evidence/a-gpt-oss-profile-313733.en.md)
- `tests/test_align/test_template/test_llm.py::test_mimo` · [Reviewed evidence](../support/evidence/e-astra2-mimo-profile-20261218.en.en.md)
- `tests/test_align/test_template/test_llm.py::test_chatglm4` · [Reviewed evidence](../support/evidence/e-astra2-chatglm4-profile-20261218.en.en.md)
- `tests/test_align/test_template/test_vision.py::test_hunyuan_ocr` · [Reviewed evidence](../support/evidence/f-astra3-hunyuanocr-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_ui_tars` · [Reviewed evidence](../support/evidence/f-astra3-ui-tars-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_ocr` · [Reviewed evidence](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_llama_vision` · [Reviewed evidence](../support/evidence/cuda-unit-327488.en.md)
- `tests/test_align/test_template/test_vision.py::test_step3_vl` · [Reviewed evidence](../support/evidence/cuda-unit-328676.en.md)
- `tests/test_align/test_template/test_vision.py::test_mplug_owl2` · [Reviewed evidence](../support/evidence/cuda-unit-329732.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis1_6` · [Reviewed evidence](../support/evidence/cuda-unit-327207.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2` · [Reviewed evidence](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_dots_ocr` · [Reviewed evidence](../support/evidence/f-astra3-dots-ocr-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_megrez_omni` · [Reviewed evidence](../support/evidence/f-astra3-megrez-omni-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_unlimited_ocr` · [Reviewed evidence](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_janus` · [Reviewed evidence](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_ocr_2` · [Reviewed evidence](../support/evidence/f-astra3-deepseek-ocr-2-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_gemma3_vision` · [Reviewed evidence](../support/evidence/f-astra3-gemma3-vision-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_gemma4` · [Reviewed evidence](../support/evidence/f-astra3-gemma4-vision-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_interns1` · [Reviewed evidence](../support/evidence/f-astra3-intern-s1-mini-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_llava` · [Reviewed evidence](../support/evidence/f-astra3-llava-next-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_llava_hf` · [Reviewed evidence](../support/evidence/f-astra3-llava-hf-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision1_5` · [Reviewed evidence](../support/evidence/f-astra3-llava-onevision-15-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_medgemma3_vision` · [Reviewed evidence](../support/evidence/f-astra3-medgemma3-vision-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv` · [Reviewed evidence](../support/evidence/f-astra3-minicpm-v-4-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis1_6_llama3` · [Reviewed evidence](../support/evidence/f-astra3-ovis16-siglip-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_paligemma` · [Reviewed evidence](../support/evidence/f-astra3-paligemma-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_phi3_vision` · [Reviewed evidence](../support/evidence/f-astra3-phi35-vision-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_phi4_vision` · [Reviewed evidence](../support/evidence/f-astra3-phi4-vision-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_sailvl2` · [Reviewed evidence](../support/evidence/f-astra3-sailvl2-cudnn19-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_sensenova_si` · [Reviewed evidence](../support/evidence/f-astra3-sensenova-si-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_glm_ocr` · [Reviewed evidence](../support/evidence/f-astra3-glm-ocr-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_paligemma2` · [Reviewed evidence](../support/evidence/f-astra3-paligemma2-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr_1_5` · [Reviewed evidence](../support/evidence/f-astra3-paddleocr-vl15-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_gemma3n` · [Reviewed evidence](../support/evidence/f-astra3-gemma3n-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_doc_owl2` · [Reviewed evidence](../support/evidence/f-astra3-docowl2-attention-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_keye_vl` · [Reviewed evidence](../support/evidence/f-astra3-keye-vl-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_keye_vl_1_5` · [Reviewed evidence](../support/evidence/f-astra3-keye-vl-15-image-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_mplug_owl3` · [Reviewed evidence](../support/evidence/f-astra3-mplug-owl3-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_glyph` · [Reviewed evidence](../support/evidence/f-astra3-glyph-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_vl_batch_infer` · [Reviewed evidence](../support/evidence/f-astra3-qwen25-vl-batch-profile-20261219.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_8b` · [Reviewed evidence](../support/evidence/b-astra2-internvl3-8b-profile-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_qwen3_vl` · [Reviewed evidence](../support/evidence/f-astra3-qwen3-vl-profile-20261218.en.md)
- `tests/test_align/test_template/test_llm.py::test_telechat2` · [Reviewed evidence](../support/evidence/e-astra2-telechat2-profile-20261219.en.en.md)
- `tests/test_align/test_template/test_llm.py::test_internlm` · [Reviewed evidence](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.en.en.md)
- `tests/test_align/test_template/test_llm.py::test_internlm3` · [Reviewed evidence](../support/evidence/e-astra2-internlm3-profile-20261217.en.en.md)
- `tests/test_align/test_template/test_llm.py::test_minicpm` · [Reviewed evidence](../support/evidence/e-astra3-minicpm4-profile-20261217.en.en.md)
- `tests/deploy/test_dataset.py::test_vllm_origin` · [Reviewed evidence](../support/evidence/cuda-unit-324807.en.md)
- `tests/test_align/test_padding_side.py::test_mllm` · [Reviewed evidence](../support/evidence/cuda-unit-325251.en.md)
- `tests/deploy/test_dataset.py::test_pt` · [Reviewed evidence](../support/evidence/cuda-unit-325739.en.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · [Reviewed evidence](../support/evidence/e-astra3-deepseek-r1-profile-20261217.en.en.md)
- `tests/test_align/test_padding_side.py::test_llm` · [Reviewed evidence](../support/evidence/cuda-unit-330128.en.md)
- `tests/deploy/test_logprobs.py::test_vllm_vlm` · [Reviewed evidence](../support/evidence/cuda-unit-314030.en.md)
- `tests/test_align/test_template/test_vision.py::test_deepseek_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-janus-deepseek-vl-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_florence` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-florence-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_llava_onevision_hf` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-llava-onevision-hf-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_paddle_ocr` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-paddle-ocr-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_glm_edge_v` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-glm-edge-v-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-got-ocr2p0-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_mineru2_5_pro` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-mineru2p5pro-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_video.py::test_ovis2_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-ovis2p5-video-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_video.py::test_internvl2_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-internvl2p5-video-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_video.py::test_qwen3_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-qwen3vl-video-original-cuda-20261213.en.md)
- `tests/test_align/test_template/test_audio.py::test_qwen3_asr` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-qwen3asr-audio-original-cuda-20261213.en.md)
- `tests/infer/test_transformers_engine.py::test_batch_infer` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-qwen-original-l2-20261213.en.md)
- `tests/infer/test_transformers_engine.py::test_single_infer_with_system` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-qwen-original-l2-20261213.en.md)
- `tests/infer/test_transformers_engine.py::test_stream_infer` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-qwen-original-l2-20261213.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_hf` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-internvl3-hf-original-l2-20261214.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_5_hf` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-internvl35-hf-original-l2-20261215.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis2_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-ovis2p5-vision-original-cuda-20261216.en.md)
- `tests/deploy/test_logprobs.py::test_pt` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-qwen2-7b-pt-l2-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_mplug3` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-mplug3-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_valley` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-valley-20261218.en.md)
- `tests/test_align/test_template/test_audio.py::test_midashenglm` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-midashenglm-20261219.en.md)
- `tests/test_align/test_template/test_audio.py::test_qwen2_audio` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-qwen2-audio-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_omni` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-qwen2-5-omni-20261219.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/qwen2-5-state-309572.en.md)
- `tests/infer/test_main.py::test_dataset` · CUDA L2 · [Reviewed paired evidence](../support/evidence/g-dataset-stream-20261217.en.md)
- `tests/models/test_llm.py::test_llama3` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-llama3-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · CUDA L2 · [Reviewed paired evidence](../support/evidence/internvl3-9b-state-315688.en.md)
- `tests/eval/test_eval.py::test_eval_native` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-arc-20261219.en.md)
- `tests/train/test_sample.py::test_sampling` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-sampling-20261218.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · CUDA L2 · [Reviewed paired evidence](../support/evidence/minicpmo-state-310598.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/minicpmv4-5-state-310526.en.md)
- `tests/llm/test_template.py::TestTemplate::test_template` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-gptq-block1-270496-20261216.en.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv4_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-minicpmv4-5-20261219.en.md)
- `tests/test_align/test_template/test_video.py::test_minicpmv` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-minicpmv-20261218.en.md)
- `tests/deploy/test_logprobs.py::test_lmdeploy` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-lmdeploy-20261218.en.md)
- `tests/test_align/test_template/test_video.py::test_qwen2_5_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-qwen2-5-vl-20261219.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/lmdeploy-deepseek_vl-pipeline-307332.en.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · CUDA L2 · [Reviewed paired evidence](../support/evidence/skywork-o1-state-309636.en.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · CUDA L2 · [Reviewed paired evidence](../support/evidence/llama3-agent-state-307668.en.md)
- `tests/test_align/test_template/test_video.py::test_keye_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-keye-vl-20261219.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/g-astra2-qwen2-vl-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_qwen2_5_vl` · CUDA L2 · [Reviewed paired evidence](../support/evidence/g-astra2-qwen2-5-vl-20261218.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · CUDA L2 · [Reviewed paired evidence](../support/evidence/lmdeploy-internvl2-pipeline-307045.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · CUDA L2 · [Reviewed paired evidence](../support/evidence/lmdeploy-internvl2_5-pipeline-307325.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · CUDA L2 · [Reviewed paired evidence](../support/evidence/minicpmv4-6-state-310099.en.md)
- `tests/train/test_sft.py::test_full_sft_minimal` · CUDA L2 · [Reviewed paired evidence](../support/evidence/a-full-sft-state-20261217.en.md)
- `tests/export/test_quant.py::test_lora_merge_export_minimal` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-merge-training-logits-20261223.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · CUDA L2 · [Reviewed paired evidence](../support/evidence/mistral-2512-thinking-state-311093.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · CUDA L2 · [Reviewed paired evidence](../support/evidence/mistral-2512-state-310537.en.md)
- `tests/train/test_sft.py::test_resume_from_checkpoint` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-306843.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3_guard` · CUDA L2 · [Reviewed paired evidence](../support/evidence/qwen3guard-complete-l2-307370.en.md)
- `tests/test_align/test_template/test_llm.py::test_yufeng_xguard` · CUDA L2 · [Reviewed paired evidence](../support/evidence/yufeng-complete-l2-307423.en.md)
- `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` · CUDA L2 · [Reviewed paired evidence](../support/evidence/b-omni-vision-313090.en.md)
- `tests/train/test_embedding.py::test_embedding` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-314576.en.md)
- `tests/test_align/test_template/test_audio.py::test_step_audio2_mini` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-315202.en.md)
- `tests/train/test_multilabel.py::test_reg_mllm` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-316943.en.md)
- `tests/train/test_multilabel.py::test_reg_llm` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-317142.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen3` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-317143.en.md) · `257281.0` → `317143.0` · Previous profile [`257281.0` → `278082.0`](../support/evidence/a-astra2-qwen3-4b-profile-20261219.en.md) · [RoPE 313154.0](../support/evidence/cuda-unit-313154.en.md)
- `tests/train/test_sft.py::test_template` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-318391.en.md)
- `tests/test_align/test_template/test_audio.py::test_qwen_audio` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-318643.en.md)
- `tests/test_align/test_template/test_audio.py::test_xcomposer2d5_ol` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-318883.en.md)
- `tests/general/test_model.py::test_qwen2` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-319146.en.md)
- `tests/train/test_ppo.py::test_rm` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-319199.en.md)
- `tests/train/test_cls.py::test_llm` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-319537.en.md)
- `tests/train/test_liger.py::test_sft` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-320155.en.md)
- `tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill` · CUDA L2 · [Reviewed paired evidence](../support/evidence/r1-tool-l2-317722.en.md) · `313335.0` → `317722.0` · [Jinja reply to supplied weather data · timing](../support/evidence/r1-tool-timing-322338.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_phi3` · CUDA L2 · [Reviewed paired evidence](../support/evidence/phi3-eager-v2-279445.en.md)
- `tests/test_align/test_template/test_vision.py::test_got_ocr_hf` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_ovis_ocr2` · CUDA L2 · [Reviewed paired evidence](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo` · CUDA L2 · [Reviewed paired evidence](../support/evidence/mpo-image-326461.json)
- `tests/train/test_freeze.py::test_lora_aligner` · CUDA L2 · [Reviewed paired evidence](../support/evidence/cuda-unit-326553.en.md)
- `tests/test_align/test_template/test_llm.py::test_deepseek_r1_distill` · CUDA L2 · [Reviewed paired evidence](../support/evidence/e-astra3-deepseek-r1-profile-20261217.en.md)
- `tests/train/test_ppo.py::test_rm` · CUDA L3 · [Training and optimizer states](../support/evidence/cuda-unit-319199.en.md)
- `tests/train/test_freeze.py::test_lora_aligner` · CUDA L3 · [Training and optimizer states](../support/evidence/cuda-unit-326553.en.md)
- `tests/test_align/test_template/test_llm.py::test_qwen2_5` · CUDA L4 · [Paired inference measurements](../support/evidence/a-astra2-qwen25-7b-1m-l4-20261221.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmo` · CUDA L4 · [Paired inference measurements](../support/evidence/f-astra2-minicpmo-image-l4-20261221.en.md)
- `tests/test_align/test_template/test_vision.py::test_internvl3_9b` · CUDA L4 · [Paired inference measurements](../support/evidence/b-astra3-internvl3-9b-l4-20261221.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_deepseek_vl` · CUDA L4 · [Paired inference measurements](../support/evidence/g-astra2-deepseek-vl-l4-20261221.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_5` · CUDA L4 · [Paired inference measurements](../support/evidence/f-astra2-minicpmv45-l4-20261221.en.md)
- `tests/test_align/test_template/test_llm.py::test_skywork_o1` · CUDA L4 · [Paired inference measurements](../support/evidence/a-astra2-skywork-o1-l4-20261221.en.md)
- `tests/test_align/test_template/test_agent.py::test_llama3` · CUDA L4 · [Paired inference measurements](../support/evidence/g-astra2-llama3-agent-l4-20261221.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2` · CUDA L4 · [Paired inference measurements](../support/evidence/g-astra2-internvl2-l4-20261222.en.md)
- `tests/test_align/test_lmdeploy_vlm.py::test_internvl2_5` · CUDA L4 · [Paired inference measurements](../support/evidence/g-astra2-internvl25-l4-20261222.en.md)
- `tests/test_align/test_template/test_vision.py::test_minicpmv4_6` · CUDA L4 · [Paired inference measurements](../support/evidence/f-astra2-minicpmv46-l4-20261223.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512_thinking` · CUDA L4 · [Paired inference measurements](../support/evidence/b-astra2-ministral-reasoning-l4-20261223.en.md)
- `tests/test_align/test_template/test_vision.py::test_mistral_2512` · CUDA L4 · [Paired inference measurements](../support/evidence/b-astra2-ministral-instruct-l4-20261223.en.md)
- `tests/export/test_quant.py::test_lora_merge_export_minimal` · CUDA L3 · [Two training updates and optimizer states](../support/evidence/b-merge-training-logits-20261223.en.md)
- `tests/train/test_sft.py::test_full_sft_minimal` · CUDA L3 · [One update and checkpoint readback](../support/evidence/a-full-sft-state-20261217.en.md)
  Steps 281215.0 and 281219.0 matched initial state and inputs, with token accuracy 70/93 and 69/93. Step 281282.0 matched all 24 layer outputs with split-K disabled for biased linear forwards. The initial 6,501 out-of-tolerance gradients fell to 101 in controlled steps 281284.0 and 281288.0, with 53 zero-mask differences. The math SDPA replay 285189.0 matched all 494,032,768 gradients from 281883.0 before the optimizer step. Step 285915.0 reused those archived gradients. All 14,281,984 logits matched and all updated parameters met tolerance with matching zero positions. Step 291629.0 passed one-step training L2 with its own gradients, checkpoint save and evaluation under math SDPA.
<a id="c-topk4-cuda-20261208"></a>

### Group C: four top-k CUDA output-device cases

Four original assertions pass under the CUDA device fixture on independent PyTorch and Jittor, with matching outputs and zero Jittor fallback. Assembly remains on CPU before the output transfer to CUDA. No GPU-only assembly or L4 claim. The other C GPU candidates remain open. [Configuration and evidence](../support/evidence/c-topk4-cuda-20261208.en.md)

<a id="c-merged-linear-cuda-20261208"></a>

### Group C: MergedLinear configured CUDA functional pass

Independent PyTorch and Jittor pass the activation/deactivation/reactivation and merge assertions with CUDA operands. Jittor fallback is zero. Original L1 is retained; controlled shared-initialization L2 is accepted below. Performance is not claimed; other C candidates remain open. [Configuration and evidence](../support/evidence/c-merged-linear-cuda-20261208.en.md)

<a id="c-adapter-peft-cuda-20261208"></a>

### Group C: Adapter and PEFT configured CUDA functional passes

Both independent backends pass the original CUDA assertions; zero Jittor fallback. Original L1 retained. Adapter forward L2 is accepted below; PEFT LoRA numerical scope remains open. [Configuration and evidence](../support/evidence/c-adapter-peft-cuda-20261208.en.md)

<a id="c-swift-forward4-cuda-20261208"></a>

### Group C: four Swift configured CUDA forward passes

Both backends pass original CUDA assertions with zero Jittor fallback. The controlled shared-initialization comparison passes L1/L2; previous independently initialized results remain in the historical evidence. [Evidence](../support/evidence/c-swift-forward4-l2-cuda-20261208.en.md)

<a id="d-infer-cli-stream-cuda-20261208"></a>

### Group D: CLI and multimodal CUDA functional L1

Four original nodes pass on native and Jittor with CUDA parameters/logits and zero Jittor fallback: both CLI templates, text streaming, and non-streaming text/image requests. Private fixture and generation-boundary conditions remain explicit; default pins and L2 are not certified. The stream original consumes text only. [Configuration and evidence](../support/evidence/d-infer-cli-stream-cuda-20261208.en.md)

<a id="d-minimind2-original-l2-20261211"></a>

### Group D: MiniMind2 original frozen-prompt L2

Original pytest L1 is reused from Native242260.0/Jittor243323.0. Candidate255838.1 on one RTX4090 matches all6400 logits of the original25-token FP16 prompt bitwise to Native242345.0, with zero fallback and unchanged0.01/0.01 budget. All57 SiLU CUDA guards pass. The task-private RMS/SiLU/official-Flash configuration is recorded; L3 is inapplicable and no L4 or default-installation claim is added. [Evidence](../support/evidence/d-minimind2-original-l2-20261211.en.md)

<a id="d-qwen15-original-l2-20261211"></a>

### Group D: Qwen1.5 GPTQ original two-prompt L2

Original pytest L1 Native242461.0/Jittor244340.0 is retained. Candidate255918.0 on one RTX4090 matches both151936-logit arrays bitwise to Native244952.0; zero fallback,168 genuine GPTQ layers,48 official Flash calls and57 SiLU guards pass. Original0.01/0.01 budget and task-private mean/rsqrt/RMS/SiLU/Flash configuration retained; no L3/L4 or default-install claim. [Evidence](../support/evidence/d-qwen15-original-l2-20261211.en.md)

<a id="d-reward-gptq-fixed-500-20261208"></a>

### Group D: bounded 8192 Reward GPTQ artifact L2

The bounded 8192 export passes its functional L1 and unchanged frozen 500-pair quality budget; this does not certify the original 32768 profile. Private branch and loader conditions apply; old failure retained, no duplicate L1 count, no default-pin or performance certification. [Evidence](../support/evidence/d-reward-gptq-fixed-500-20261208.en.md)

<a id="d-reward-original32768-frozen500-20261212"></a>

### Group D: original 32768 Reward export and frozen500 acceptance

Original 32768/256 export 257117.0 and independent artifact evaluation 257117.1 pass on one RTX 4090 each. All 144 full-length forwards complete with zero fallback. All 531 tensor payloads, including all 480 quantization arrays, match Native; both complete 500-pair score files have the same SHA. Accuracy is 0.714, delta 0, bootstrap interval [0,0], and Spearman 1.0 under the unchanged budget. Archive transfer 257117.2 uses zero GPUs; qh00 independently verifies all members and recomputes metrics. D has 20/20 applicable GPU nodes accepted; five CPU-only nodes are retained without retesting. Recorded private-core/SLEEF/Efficient-Attention prerequisites apply; no default-installation or L4 claim. [Evidence](../support/evidence/d-reward-original32768-frozen500-20261212.en.md)

<a id="d-reward-original32768-20261210"></a>

### Group D: historical original32768 functional pass and quality failure

Native251902.0 and candidate253822.0 pass the unchanged 32768/256 export on one RTX4090 each. Independent frozen500 evaluation254034.0 fails: delta-0.006, CI[-0.028,0.016], below the unchanged lower bound-0.02. The 8192 pass remains separate; no additional full-node, default-install or performance credit. [Evidence](../support/evidence/d-reward-original32768-functional-quality-20261210.en.md)

<a id="d-maxmemory-original-cuda-20261209"></a>

### Group D: original MaxMemory CUDA interaction

Native251944.0 and candidate251944.1 complete unchanged original CLI generation with two visible RTX4090 GPUs. All model parameters/forwards remain on logicalcuda:0 under the original sequential mapper; candidate fallback0. This is not a50GB hardware or distributed-compute claim. [Evidence](../support/evidence/d-maxmemory-original-cuda-20261209.en.md)

<a id="d-vlm-nf4-original-cuda-20261209"></a>

### Group D: repaired original NF4 CUDA export

Original251853.1 passes with196actual CUDA NF4 conversions and complete1710-entry persisted state, fallback0. The private native serialization patch and16executed regressions are recorded; inference quality, numerical parity and default pins remain unverified. [Evidence](../support/evidence/d-vlm-nf4-original-cuda-20261209.en.md)

<a id="d-sglang-pair-original-cuda-20261209"></a>

### Group D: original SGLang interactive and full-batch CUDA

Both originals pass: CLI Hello returns a nonempty greeting; the batch original completes20requests twice. Actual170BF16 CUDA parameters/logits and worker fallback0; factual quality, independent numerical parity and default pins remain unverified. [Evidence](../support/evidence/d-sglang-pair-original-cuda-20261209.en.md)

<a id="d-sglang-stream-original-cuda-20261209"></a>

### Group D: original SGLang streaming CUDA function

Native original reused; candidate original passes at251750.0 with170BF16 CUDA parameters, actual CUDA logits and worker fallback0. No nonempty-content, independent numerical-parity or default-pin credit. [Evidence](../support/evidence/d-sglang-stream-original-cuda-20261209.en.md)

<a id="d-plain-full100-original-cuda-20261209"></a>

### Group D: original full100-request CUDA inference

The unchanged original passes at251668.3:100 meaningful materialized replies,339BF16 CUDA parameters/logits and fallback0. Adds one L1 node; independent numerical parity remains unmeasured. [Evidence](../support/evidence/d-plain-full100-original-cuda-20261209.en.md)

[Qwen-VL-Chat](../support/evidence/cuda-unit-313979.en.md) · CUDA v2 covers turn one from 299802.0 and the corrected image turn from 324833.0. Both answers matched native 295410.0. The original image answer failed the quality check. No pytest rerun or tensor-level claim.

[Qwen2-VL pretraining](../support/evidence/pt-vision-pair-318038.json) · Step 318038.0 on one RTX 4090 compared the first vision block with and without input gradients at the frozen projection. The first difference was in LayerNorm, with 527,756 of 1,884,160 values differing by at most 1.431 × 10⁻⁶. The cached kernels use different reduction orders. Runtime dispatch remains unverified. No training update or acceptance credit.

[Transformers deployment](../support/evidence/transformers-dataset-318977.json) · Native 318977.0 and [Jittor 325739.0](../support/evidence/cuda-unit-325739.en.md) each returned choices for all 1,000 requests. First-choice text was empty or missing in 514 and 523 responses respectively. The original test prints the response count. This check does not measure answer quality.

[LMDeploy batch deployment](../support/evidence/cuda-unit-318900.en.md) · Native 311470.0 and Jittor 318900.0 each returned 1,000 responses with choices. In supplementary runs 326460.0 and 326475.0, 558 and 556 first choices were empty. Each backend reported 257 tokens for 13 responses despite the requested 256. Only response-count functionality is credited.

[Batch deployment](../support/evidence/dataset-vllm-pairs-324807.json) passed for Swift vLLM (306505.0 and 306982.0) and direct vLLM (306504.0 and 324807.0). All four runs printed 1,000, with HTTP 200 and nonempty choices for every request. Each candidate used the guarded eager worker. This covers the batch API only. Native 306504.0 logged EngineDeadError during shutdown after all responses.

[Qwen2 dataset deployment](../support/evidence/dataset-usage-306982.json) served 1,000 requests per run. Both reported 154,531 prompt tokens. Native 306505.0 reported 29,937 generated tokens and Jittor 306982.0 reported 29,098. The logs lack per-request answers. Attention and sampling backends differed. Functional evidence only.

[Qwen2-7B distributed inference](../support/evidence/qwen2-distributed-inference-330269.json) · Each distributed run used four RTX 4090 GPUs. For test_dataset_ddp at batch size 64, native 329265.0 ran out of memory on rank 1. At 16, native 329689.0 returned all 1,000 responses and candidate 329734.0 timed out after 90 minutes. For test_dataset_mp_ddp, native 328759.0 completed both 500-request shards. Candidate 329538.0 failed during cross-device concatenation and 329651.0 timed out after 60 minutes. The candidate logs contain no complete shard. Single-GPU diagnostic 330269.0 matched the first 16 prompts and labels and returned from 34 forward calls before the time limit. Neither test is accepted.


<a id="qwen2-test-vllm-origin-306856"></a>

[Qwen2 direct vLLM server](../support/evidence/cuda-unit-306856.en.md) · Official steps 274249.0 and 306856.0 passed CUDA L1 for model discovery and both request modes. Supplementary steps 327566.0 and 329965.0 matched all 42 selected tokens and log probabilities, with one tie reordered in the top five. Both returned 28622 instead of 28782. The test asserts neither arithmetic accuracy nor cross-backend probability equality.

<a id="qwen2-test-vllm-306867"></a>

[Qwen2 Swift vLLM deployment](../support/evidence/cuda-unit-306867.en.md) · Official steps 274132.0 and 306867.0 passed CUDA L1 for model discovery and both request modes. All 42 selected tokens matched. Log probabilities and top-five order differed. L2 remains unverified. Both returned 28622 instead of 28782. The test asserts neither arithmetic accuracy nor cross-backend probability equality.
[Qwen2 deployment scores](../support/evidence/deploy-logprobs-274132.json) compare native 274132.0 with Jittor eager 306867.0 using retained logs. All 21 tokens including the end token matched in each mode. Selected log probabilities matched exactly at 6 positions without streaming and 2 with streaming. Maximum absolute differences were 0.031574 and 0.057778 respectively. The ordered top five matched at 19 positions in each mode. Both backends returned 28622 for 123 × 234. The correct result is 28782. The test did not assert arithmetic correctness. Direct server runs 274249.0 and 306856.0 did not print probabilities. Only functional results are credited.

[Relative log probabilities](../support/evidence/deploy-logprob-gaps-306867.json) differed from the first token. In each mode, 19 of 21 positions ruled out a common additive shift followed by FP32 rounding. At position 17 both backends ranked the incorrect digit 6 first and the correct digit 7 third. The logs show different attention and sampling backends, but do not isolate the cause.

[Direct server diagnostics](../support/evidence/deploy-probabilities-326423.json) · Native 326422.0 and Jittor 326423.0 each reproduced all 42 rows from their respective Swift runs. Native control 326428.0 used eager execution, Triton attention and built-in sampling. Against 306867.0 the maximum selected log probability difference was 0.056635. Three top-five rankings still differed.

[Regular and streaming requests on each backend](../support/evidence/deploy-request-modes-306867.json) returned the same 21 tokens. Relative scores ruled out a common shift followed by FP32 rounding at 20 positions on native PyTorch and 18 on Jittor, including the first position on both. The streaming request also set `top_k=20` and `top_p=0.8`, so this comparison cannot isolate the effect of streaming.

[Qwen2-VL padding comparison](../support/evidence/padding-mllm-282726.json) counts identical responses across five pairs of inference settings, each with 20 examples. Native pytest passed in 282726.0 with counts of 17, 15, 17, 16 and 16. Jittor 283017.0 crashed during inference after saving the left-padding checkpoint. Four separate runs using the left and right checkpoints yielded 16, 18, 18, 16 and 18 matches. These counts measure consistency within each backend. The [complete Jittor pytest 325251.0](../support/evidence/cuda-unit-325251.en.md) subsequently passed with counts of 14, 15, 20, 15 and 14. Numerical parity remains unverified.

[Padding checkpoint comparison](../support/evidence/padding-mllm-deltas-283471.json) · All four step-124 adapters used seed 42. Across 196 LoRA updates, cosine similarity between left and right padding was 0.9753 for PyTorch and 0.9750 for Jittor. With padding matched across backends, it was 0.0152 for both sides. The saved weights differed before inference. The printed 147-token example and labels matched across runs. The full first batch was not recorded. Both isolated CPU constructors produced identical initial A matrices for all 196 modules. The original training-time initialization remains unverified.

[Padding updates](../support/evidence/padding-mllm-updates-283471.json) · For each padding side all 392 Jittor LoRA tensors changed between steps 100 and 124. At step 124 each of the 196 A matrices on each side differed from its PyTorch counterpart by at least 0.02328 in one coordinate. This exceeds the conditional shared-start bound of 0.01352 under ideal AdamW with cosine decay. The inference crash remains unresolved.

[Qwen2-VL initialization](../support/evidence/padding-mllm-meta-283471.json) · With the model structure included, PEFT created the same 196 modules in the same order, but every initial LoRA A matrix differed. On Jittor, constructing just the visual Conv3d on CPU reproduced the random state after model construction and the first A matrix. PyTorch kept this weight on meta and preserved the random state. This offline comparison does not establish the cause of the inference crash.

<a id="d-logprobs-original-cuda-20261209"></a>

### Group D: two original logprobs CUDA functions

Both originals pass with native references reused;339BF16 candidate parameters/logits are CUDA, fallback0. All2067 returned probability scalars are finite with two top candidates per token. This adds two L1 nodes, without independent probability-parity or performance credit. [Evidence](../support/evidence/d-logprobs-original-cuda-20261209.en.md)

<a id="d-logprobs-native-cuda-20261208"></a>

### Group D: native logprobs reference stage

Earlier native-only reference stage; candidate originals and returned probability fields are now covered by the December9record above. This historical section itself adds no count. [Configuration and evidence](../support/evidence/d-logprobs-native-cuda-20261208.en.md)

<a id="c-swift-state-cuda-20261208"></a>

### Group C: five Swift serialization/reload CUDA originals

Five paired L1 original passes with zero candidate fallback. Numerical scope and weak original control-flow assertions are documented; BF16 L1 is now accepted below; independent BF16 L2 remains open. [Evidence](../support/evidence/c-swift-state-cuda-20261208.en.md)

<a id="c-neft-cuda-20261208"></a>

### Group C: NEFT and NEFT-LoRA CUDA functional passes

Both independent backends pass original CUDA assertions, with zero candidate fallback. Bounded L1 evidence; raw cross-backend output parity remains unestablished. [Evidence](../support/evidence/c-neft-cuda-20261208.en.md)

<a id="c-peft-reload-cuda-20261208"></a>

### Group C: PEFT reload, AdaLoRA and dtype CUDA originals

Three paired original L1 passes with CUDA comparison operands and zero candidate fallback. Raw cross-backend numerical alignment is not claimed. [Evidence](../support/evidence/c-peft-reload-cuda-20261208.en.md)

<a id="c-extra-state-vit-cuda-20261208"></a>

### Group C: extra state and ViT CUDA originals

Three paired original L1 passes, CUDA comparisons and zero candidate fallback. Two extra-state classifier L2 checks are now accepted below; ViT TF32-off L2 is accepted below; earlier default-precision failures remain. [Evidence / 证据](../support/evidence/c-extra-state-vit-cuda-20261208.en.md)

<a id="c-part-cuda-20261208"></a>

### Group C: Part CUDA original

Paired L1 with original meta restoration and CUDA comparisons; independent L2 and runtime publication remain open. [Evidence / 证据](../support/evidence/c-part-cuda-20261208.en.md)

<a id="c-switching-cuda-20261208"></a>

### Group C: multi-adapter switching CUDA original

Paired L1 with original meta offload and two CUDA comparisons; default thread scope. Independent switching L2 is accepted below; runtime publication remains open. [Evidence / 证据](../support/evidence/c-switching-cuda-20261208.en.md)

<a id="c-extra-state2-l2-cuda-20261208"></a>

### Group C: two extra-state CUDA L2 passes

Strict independent numerical equality of original classifier persistence operands. L1 reused; no gradient/training/performance claim. [Evidence / 证据](../support/evidence/c-extra-state2-l2-cuda-20261208.en.md)

<a id="c-switching-l2-bf16-cuda-20261208"></a>

### Group C: switching CUDA L2 and BF16 L1

Four retained CUDA operand pairs pass independent numerical comparison; the BF16 original passes with actual BF16 CUDA logits. Runtime release and BF16 independent L2 remain open. [Evidence / 证据](../support/evidence/c-switching-l2-bf16-cuda-20261208.en.md)

<a id="c-merged-adapter-l2-cuda-20261209"></a>

### Group C: MergedLinear and Adapter CUDA L2

Two originals with shared native initialization pass14 independent CUDA operand pairs;L1 reused without double counting. [Evidence / 证据](../support/evidence/c-merged-adapter-l2-cuda-20261209.en.md)

<a id="c-peft-reload-l2-cuda-20261209"></a>

### Group C: PEFT LoRA reload CUDA L2

All144 independent CUDA operand pairs match exactly; original L1 reused. [Evidence / 证据](../support/evidence/c-peft-reload-l2-cuda-20261209.en.md)

<a id="c-part-l2-cuda-20261209"></a>

### Group C: Part CUDA L2

All22 independent original CUDA operand pairs pass, including the saved768x768 Part weight and adapter offload/switching logits. [Evidence / 证据](../support/evidence/c-part-l2-cuda-20261209.en.md)

<a id="c-neft-l2-api-cuda-20261209"></a>

### Group C: NEFT-LoRA CUDA L2 and negative API scope

All154 independent NEFT-LoRA operand pairs pass; two original API-only GPU scopes are reused with their weak-assertion limitation stated. [Evidence / 证据](../support/evidence/c-neft-l2-api-cuda-20261209.en.md)

<a id="c-multiple-adapters-l2-cuda-20261209"></a>

### Group C: multiple-adapter CUDA L2

All240 independent original adapter-state operand pairs are bitwise equal under genuine native initialization. [Evidence / 证据](../support/evidence/c-multiple-adapters-l2-cuda-20261209.en.md)

<a id="c-peft-state-find-cuda-20261209"></a>

### Group C: PEFT state CUDA L2 and model lookup

All548 original PEFT state operands are bitwise equal; original CUDA model lookup passes with all201 parameters,2 buffers and12 query modules on CUDA. Lookup has no numeric L2 requirement. [Evidence / 证据](../support/evidence/c-peft-state-find-cuda-20261209.en.md)

<a id="c-neft-plain-l2-cuda-20261209"></a>

### Group C: ordinary NEFT CUDA L2

All800 original NEFT operands pass independent comparison under genuine native noise replay. [Evidence / 证据](../support/evidence/c-neft-plain-l2-cuda-20261209.en.md)

<a id="c-peft-ada-dtype-dora-cuda-20261209"></a>

### Group C: AdaLoRA, dtype and DoRA CUDA L2

All2104 original complete operands pass independent comparison; DoRA derived magnitudes are never replayed. [Evidence / 证据](../support/evidence/c-peft-ada-dtype-dora-cuda-20261209.en.md)

<a id="abc-unit-acceptance-20261209"></a>

### Groups A/B/C official unit acceptance

The ledger includes existing A and C evidence and three newly registered B CUDA L1 originals. [Acceptance ledger](../support/unit-acceptance-ledger-20261209.en.md#abc-unit-acceptance)

<a id="efg-unit-acceptance-20261209"></a>

### Groups E/F/G official unit acceptance

The ledger records 11 official nodes. This update adds the two verified Jittor CUDA originals, Janus and LLaVA-OneVision, to CUDA L1. [Acceptance ledger](../support/unit-acceptance-ledger-20261209.en.md)

G also has five reviewed CPU-only Agent template originals (5/5, zero GPU), with preserved assertions and no CUDA L1 credit. [CPU evidence (Chinese)](../support/evidence/g-cpu-agent-five-20261214.md)

<a id="c-approved-precision-l2-cuda-20261209"></a>

### Group C: FP32 injection and ViT CUDA L2

All150 independent original operands pass under the reviewed FP32 precision contract; The prior BF16 failure is retained; subsequent bounded acceptance is recorded below. [Evidence / 证据](../support/evidence/c-approved-precision-l2-cuda-20261209.en.md)

<a id="c-bf16-injection-l2-cuda-20261209"></a>

### Group C: BF16 injection CUDA L1/L2

Unchanged original assertions and all146 independent operand pairs pass on the bounded public source. C now has33 accepted GPU nodes,63 host nodes and5 official skips. [Evidence / 证据](../support/evidence/c-bf16-injection-l2-cuda-20261209.en.md)

[Latest seven-group verification records](../support/evidence/seven-group-unit-sync-20261209.en.md)

D original-scope GPU acceptance is limited to thirteen unchanged-workload original configurations; bounded8192-block Reward quality is separate; the historical balanced D scope in this evidence contains 23 IDs. [Scope and evidence](../support/evidence/d-maxmemory-original-cuda-20261209.en.md)


| Configuration / device | Selection and reproducibility | State / limitation |
|---|---|---|
| Selected official host nodes / CPU | Original tool and CLI for each batch in the [execution summaries](#execution-results); unpublished wrappers and missing original commands are marked. See [testing notes](testing.en.md). | Partially verified; raw logs retained privately |
| Selected official nodes / NVIDIA CUDA | Original tool/CLI and independent reference in the [execution summaries](#execution-results); see [testing notes](testing.en.md). | L1 290, L2 146, L3 11, L4 33; levels overlap; full row open |

Parameterized cases count by deduplicated collected node. Levels overlap; L4 counts companion performance comparisons. These bounded historical results do not certify current default pins.

[Upstream source index](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests) (source, not execution evidence) · [Execution summaries](#unit-execution-summaries) · [Testing notes](testing.en.md)

<a id="unit-execution-summaries"></a>

### Execution summaries

<a id="unit-execution-general"></a>

#### Message preprocessing and model loading

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/general/test_data_preprocess.py`.

Selected CPU/host: 14; CUDA L1/L2/L3/L4: 1/0/0/0. Original Jittor/native batches: [Jittor data-preprocess7-candidate-v1-official · 7/0/0](#execution-data-preprocess7-candidate-v1-official), [PyTorch data-preprocess7-native-v1-junit · 7/0/0](#execution-data-preprocess7-native-v1-junit), [Jittor messages-host4-candidate-v1-official · 4/0/0](#execution-messages-host4-candidate-v1-official), [PyTorch messages-host4-native-v1-junit · 4/0/0](#execution-messages-host4-native-v1-junit), [Jittor provider-messages-host3-candidate-v1-official · 3/0/0](#execution-provider-messages-host3-candidate-v1-official), [PyTorch provider-messages-host3-native-v1-junit · 3/0/0](#execution-provider-messages-host3-native-v1-junit); Pending. Raw logs retained privately; source links alone are not execution evidence.

<a id="unit-execution-infer"></a>

#### Inference and request limits

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/infer/test_infer_engine_limits.py; tests/infer/test_transformers_engine.py`.

Selected CPU/host: 3; CUDA L1/L2/L3/L4: 3/0/0/0. Original Jittor/native batches: [Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle); [Jittor transformers-engine-candidate · 0/0/0 · collection error](#execution-transformers-engine-candidate), [Jittor transformers-engine-candidate-v2 · 0/0/0 · collection error](#execution-transformers-engine-candidate-v2), [Jittor transformers-engine-candidate-v3 · 0/0/0 · collection error](#execution-transformers-engine-candidate-v3), [Jittor transformers-engine-candidate-v5 · 3/0/0](#execution-transformers-engine-candidate-v5), [PyTorch transformers-engine-oracle · 3/0/0](#execution-transformers-engine-oracle), [PyTorch transformers-engine-oracle-placement-v2 · 3/0/0](#execution-transformers-engine-oracle-placement-v2). Raw logs retained privately; source links alone are not execution evidence.

<a id="unit-execution-llm"></a>

#### LLM template inference

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/llm/test_template.py; tests/llm/test_custom.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 2/1/0/1. Original Jittor/native batches: [PyTorch gptq-native-original · 1/0/0](#execution-gptq-native-original), [Jittor gptq-jittor-original · 1/0/0](#execution-gptq-jittor-original), [Jittor a-nemotron-supported-profile-original-262933 · 1/0/0](#execution-a-nemotron-supported-profile-original-262933). Raw logs retained privately; source links alone are not execution evidence.

Retained MiniMind2 originals were rechecked: native Step 242260.0 and Jittor Step 243323.0 each passed 1/1 on the same RTX 4090, with zero candidate fallback. Execution used documented private asset resolution, the former minimind registry alias and missing import bindings; this does not certify the default environment. Frozen-logit L2 remains failed (121/6400). No whole-node or performance pass is granted, and aggregate counts are unchanged. See the [bounded original evidence](../support/evidence/a-minimind-existing-original-20261208.md). Next Nemotron gap260670.0 is actually running on qh04 with one RTX4090. Before submission,11 exact assets including8381129342-byte weights were fully SHA-checked, with dependencies/CLI and15792 cache identities verified. Historical same-configuration steady peak about8.4GB is scheduling evidence only. Native exactly reproduced old15-token/33stage/logits and captured17 full-token internal boundaries/about5.1MB with byte-exact observer logits/stages. Current448c771 Candidate is bootstrapping in the same allocation; old700275 provenance is separate. Accepted L1/L4 are reused. Totals remain42 complete/66 remaining. 260670.0 (qh04, one RTX4090) retained exact Native old inputs/33 stages/logits and fidelity of17 internal boundaries. Candidate was killed by the32GiB host cgroup at load_model, MaxRSS33524940KiB, before forward; this is neither a numerical failure nor proven GPU-VRAM OOM. 260700.0 (qh10, one RTX4090) reproduced the old Native public first Norm and captured actual aten GPU statistics. Half/float32 mean/rstd were identical; sequential affine math using those statistics differed in57 half elements, while a final IEEE FMA exactly reproduced all46080 float32/half outputs. 260711.0 (qh04, one RTX4090) preserved public output in the original kernel and readonly observer, fallback0. With actual Jittor statistics, a task-local FMA reduced58 half differences to3; Native statistics plus FMA gave0. All raw records were SHA-verified; diagnostic completion gives no official L2 credit. Minimal candidate33d0587 makes CUDA inference LayerNorm affine math use explicit FMA, retaining reduction and double-overflow fallback, with a public regression covering both row layouts/F16/F32. GPU validation and source publication remain open. 260745.0 is running on qh04, one RTX4090/64GiB host: four CUDA source regressions and public-operator hardgate first, then Candidate-only original15-token/FP16 model with Native260670.0 reused, followed by Source Core CUDA. Core/Smoke publication gates are not claimed passed. Totals remain42 complete/66 remaining. 260745.0 (qh04, one RTX4090) ended FAILED1:0: three existing CUDA regressions passed with zero skips. The new test failed its input-contrast assertion before output comparison; the original model and Source Core never started. Its coefficients did not expose the actual GPU rounding boundary. df9765b changes only new-test inputs; all assertions, production kernels and three existing tests are unchanged. CPU checks distinguish FMA/sequential rounding at four adjacent float32 normalizers. 260762.0 is actually running on qh04, one RTX4090/64GiB host, retrying only the new test and reusing the three passes; public-operator gate, original Candidate L2 and Source Core follow in the same allocation. Historical241060.0/241067.0 host peaks were48741112/48727848KiB with64GiB requested, confirming the earlier32GiB preset was insufficient. Totals remain42 complete/66 remaining; source GPU validation/publication remain open. 260762.0 (qh04, one RTX4090) passed the fourth CUDA regression and public FMA operator gate; the original model and read-only observer completed with byte-exact fidelity and zero fallback. Comparison stopped at parameter identity: four LayerNorm parameters were FP32 versus Native FP16, so no L2 credit. The previously verified1adf60a constructor fix was absent from this source branch; it is now reused unchanged as8ffdc03, with default/explicit dtype regression4b2498c. 260775.0 is actually running on qh04, one RTX4090/64GiB host, testing the constructor then only the Candidate original-configuration comparison; Native260670 and four CUDA regression passes are reused. Totals remain42 complete/66 remaining; Source Core/Smoke and source publication remain open. 260775.0 ended FAILED1:0: retained Nemo L2 still fails47989/256000 logits at atol=rtol=0.01, despite parameter identity,observer fidelity and zero fallback. Both layer21 residual additions match exact sums rounded once toFP16 for all46080 elements per backend, so the first over-bound output does not justify an addition patch. Source Core finishes with234 Torch CUDA passes; Native CUDA130 passes/one existing CPU-fallback policy conflict/10 skips/two expected failures. Five targeted regressions passed, but Core is not fully green; Smoke/source publication remain open. Nemo Welford diagnostic260886.0 failed on one actual RTX4090 at qh04: public LayerNorm still exactly reproduced260711.0 FMA bytes,with three FP16 differences versus Native. The task-local custom declarations in cuda_src failed compilation before Welford ran; this is neither numerical failure nor acceptance. The diagnostic retry moves declarations to cuda_header only; production code,frozen inputs and tolerance are unchanged,and Native260700.0 statistics are reused. V2 step260900.0 also failed before kernel execution because Jittor scalar aliases are unavailable at header scope. V3 places only plain-float state/helpers in the header and retains the main kernel in cuda_src; standalone syntax checks pass for both variants without GPU execution or framework import,not runtime acceptance. Latest retry260914.0 ended COMPLETED on one actual4090; diagnostic completed=True. Per-mode mean,rstd and output byte comparisons are retained in JSON; no official L2/L4 credit. Step260914.0 completed0:0 on one4090 at qh04. Both variants reproduce all15means,15rstd values and46080FP16 outputs byte-for-byte versus the actual260700.0 CUDA reference,with zero fallback and276720raw-array bytes. The public kernel three differences become zero in the task-local Welford experiment. Production repair and full-model L2 still require independent validation; no official credit is assigned. Totals remain42 complete/66 remaining; prior full-model L2 failure and accepted L1/L4 are preserved. Step260935.0(qh04,one RTX4090) validates a SHA-pinned two-file uncommitted Welford patch on base4b2498c: all five CUDA normalization regressions pass with zero skips,and public firstNorm reproduces all46080Native FP16 values byte-for-byte. Original15-token full-model L2 still fails:33047/256000logits exceed retained atol=rtol=0.01,max_abs0.0625; own-observer fidelity,layer21 parameter identity and zero fallback hold. Embedding last-token values match,while decoder block0already differs at394values(max_abs3.0517578125e-05); first over-tolerance sampled stage remains22. This locates a layer boundary,not an internal operator; firstNorm repair gives no full-model acceptance. Source Core is running,structure and Smoke gates remain open,and the source patch is not committed/published. A readonly first-block capture is offline-ready,reusing these five gates and recording actual attention/mask/RoPE/cache with reference fidelity. Existing same-key260935 remains in flight; no duplicate is submitted. Totals stay42complete/66remaining. Terminal update:260935.0 passes five targeted CUDA normalization tests,but full-model L2 still fails. Source Core:Native130passed/1failed/10skipped/2xfail,Torch234passed;structure1574passed/6failed/4skipped;layout passes,Smoke not run. The owned missing gradient-route registration is corrected on Mac with five direct static assertions passing;formal retest is pending. Other failures remain recorded,and the source patch is unpublished. Step260990.0(qh04,one4090) has ten byte-identical actual attention-backward tensors across two real classification microsteps,but181/393parameter gradients differ,the highest differing layer is25. Observer fidelity is not established,and this does not implicate layer26cuDNN. Step261037.0(qh04,one4090) reproduces all11historical Native boundaries and the complete260935Candidate logits/stages. Own observers,parameter fingerprints,and zero fallback hold. Embedding,firstNorm,Q/K/V projections,and cos/sin are byte-identical across backends;the first sampled difference is174/46080O-projection input values,max_abs6.103515625e-05. The internal operator is not established. Next replay original RoPE/emptyDynamicCache/GQA/SDPA without model weights,first reproducing each own saved output. Home currently has zero available bytes and A has no running CUDA job;prepare locally until durable log/evidence reserve passes. Totals42complete/66remaining;no new official credit. Space subsequently recovered:offline preflight verified3979345920available Home bytes,frozen inputs,original TF source,matching cache,and three-file source snapshot. Step262128.0is actually running on qh04 with one RTX4090 and matching CUDA/NVML UUID,using private scratch before model-free attention replay and formal gradient-route pytest. No model weights or downloads;raw evidence budget4MiB per backend. The earlier zero-space snapshot is resolved;running is not acceptance.

Qwen2-0.5B passes L2 for three original official nodes:261093.4 has3passes/no skips;261093.5 reuses Native248461.0, with bytewise equality and maximum error0 across all last-position full-vocabulary logits for67forwards/268arrays and matched full parameter state,tokens/masks/positions,argmax and responses. One RTX4090,zero fallbacks. Only L2+3 is added; existing L1 is retained,the private core integration has no installable release,and no complete-node/default-installation acceptance is added. [Original L2 evidence](../support/evidence/b-qwen-original-l2-20261213.en.md). Step262128.0COMPLETED0:0(qh04,one4090):both model-free replays exactly reproduce their respective261037outputs with observer fidelity. Post-RoPEQ/K,post-empty-cacheK/V,and GQA-expandedK/V are byte-identical across backends. The first differing operator boundary is SDPA output:174/46080FP16values,max_abs6.103515625e-05,zero local violations of retained0.01tolerance. Full-model L2 is still failed at33047final logits. Candidate fallback0;1413120raw bytes per backend SHA-verified. Formal gradient-reference registry pytest passes18/18,zero skips,resolving the owned declaration gap;other Core/structure failures and pending Smoke remain. Next establish actual SDPA backend identities,requiring Native default-reference reproduction before CPU-profiler operator capture and controlled backend comparisons;Candidate backend identity is read-only. No production math or original-test change. Totals42complete/66remaining. Step262160.0COMPLETED0:0(qh04,one4090):Native CPU profiler identifies default aten::_scaled_dot_product_flash_attention,and forcedFlash reproduces it byte-for-byte. Candidate actually selects _cudnn_fused_attention,with twoFlash no_backend misses. ForcedNativecuDNN and Efficient both exactly reproduce Candidate original output,including all174differences from Native default. Both own-reference and observer gates hold;fallback0. This establishes backend-selection numerics on the frozen input,not incorrect cuDNN mathematics. Full-model L2 remains failed;42complete/66remaining. ExistingFlash2.8.3source/headers,2595files55961516bytes,match priorSHA pins;FP16hdim128files exist. Next enable the existing publicoptionalFlash bridge in a private environment and compare the same frozen input with original Native defaultFlash. No production-math change;reuse18registry and fiveNormalization passes. Step262180.0(qh04,one4090)FAILED1:0:the readonlycollector assumed raw jittor_core.Var from Flash had Torch stride(). FP16extension build and two compute calls completed,with byte-identical unobserved/observed outputs. Saved scalar records show104differences from Native,max_abs0.000244140625,zero local retained-tolerance violations,but complete raw arrays/route metadata are missing;noL2credit. Preserve failure. Task-localv2only reads stride when callable,otherwise records null and actual class;no production math/tolerance change. Next allocation first completes microcapture and actualFlashhits/fallback/fidelity gates,then immediately runs Candidate-only whole-model original15tokenprefill logits/stages using exact assets. ReuseNative261037andSource5+18. Totals42complete/66remaining. Step262230.0(qh04,one4090) completes the FP16 Flash observer metadata repair with byte-exact own outputs,two actual Flash hits and zero fallback,but104values still differ from Native. Same-allocation original15-token model capture has64Flash hits and30651/256000logits outside retained atol=rtol=0.01,max_abs0.0625;L2 fails. Step262274.0(qh04,one4090) fails a task observer added byte-equality gate on generated buffers;two own logit SHA values match,but current parameter fingerprints were not persisted and original assertions were not reached. Historical257281file-only audit finds399byte-identical parameters and one FP32 rotary buffer value differing by2.9103830456733704e-11,within the established FP32 tolerance. Historical state does not certify current parameters. The v2 observer persists originals first,retains exact parameter identity and existing buffer floating tolerance,and leaves BF16 logit thresholds unchanged. Step262390.0 is running on qh04 with one4090,reusing Native references and accepted L1. Native pinned upstream build files include UNFUSE_FMA,absent from the current Candidate defaults;Step262355.0 runs on qh04 with one4090,adding only that task-local define and checking actual compiler object metadata. The microoperator must reproduce Native bytes before same-allocation model capture. This is not yet a proven full root cause or production source repair. Neither running Step earns acceptance;A totals remain42complete/66remaining. Step262355.0(qh04,one4090) completes0:0,with six actual CUDA compilation units verifying only the added UNFUSE_FMA define. The attention micro replay and all sampled block0 internal boundaries in the model are byte-identical to Native;own observer fidelity and zero fallback hold. Full15-token prefix L2 still fails46256/256000logits at retained0.01tolerance,max_abs0.0625. Saved last-token stages0–3match and stage4first differs at1396values;this does not establish earlier full-sequence equality. Step262423.0 is allocated one actual4090 on qh04,retaining original15-token inputs and each previous full-model output fidelity gate,collecting block3 internal boundaries and full first-four-block sequences without another original L1. Qwen3Step262390.0 remains running. Preserve prior cuDNN/defaultFlash failures and open source gates;A totals42complete/66remaining. Step262390.0(qh04,one4090) completes0:0. The repaired readonly collector reproduces the prior own logit SHA and both arms match byte-for-byte. All399current parameters match Native bytes;one generated FP32 buffer value differs by2.9103830456733704e-11,within its original tolerance. Current state fingerprint and39numeric arrays are persisted/SHA-verified,with72actualFlash hits,zero fallback and about5.67MBnumeric evidence. Numerical acceptance still fails:118796/151936logits exceed established BF16 rtol0.016/atol1e-5,and123749exceed the retained additional diagnostic guard,max_abs0.46875. Readonly38-boundary comparison finds identical embeddings and431different block00output values,65outside original BF16 thresholds. Full original assertions are not executed. The offline-ready single-define counterpart is Job262443,requesting one GPU;actual Step/allocation are not established at submission. It adds only UNFUSE_FMA and retains model,original prefix,generation settings,own two-arm fidelity and tolerance,alongside the old default-build results. Step262423.0 remains in flight;A totals42complete/66remaining. Step262423.0(qh04,one4090) completes0:0 with byte-exact own previous full-model outputs,observer fidelity and actual single-define build proof. Complete decoder0/1sequences match Native;block2already differs at283values,max_abs0.0001220703125,zero local0.01tolerance violations. Its last token matches,so prior last-token stage4is not the first complete-sequence difference. Block3starts with differing inputs and cannot identify the initial faulty operator. Full-model L2 still fails46256values. Step262443.0(qh06,one4090) completes the macro counterpart with399exact parameters,own-arm fidelity,original generated-buffer tolerance,six verified CUDA units and zero fallback. Qwen3complete embeddings/block0now match and the first difference moves to block1,but100143logits still exceed original BF16 limits,106217the additional guard,max_abs0.3125. No L2 credit or global production fix is claimed. Steps262464.0and262496.0each run on one actual4090 on qh04:isolated Nemo block2,and current Qwen block1reusing accepted Native258519,respectively. Each must first reproduce its own complete historical block output. Nemo offline extraction first stopped on an incorrect FP16-storage assumption;after verifying BF16storage,the original FP16runtime cast yields10parameters/about164MB,retaining failure and storage/runtime SHAs. Qwen reuses11existing checkpoint slice indices/about202MB without new weight copies. The4GiBsingle-block memory bound is conservative,not measured peak. No original L1replay,production-default math or tolerance change;A totals42complete/66remaining. Step262464.0(qh04,one4090) reproduces each own full-model block2output byte-for-byte,with observer fidelity and ten exact FP16parameters per side. InputNorm and Q/K/Vprojections match;first sampled difference is one o_proj-input FP16value,max_abs1.9073486328125e-6. Model-free262554.0(qh04,one4090) completes0:0,reproduces original attention outputs,and proves identical post-RoPEQ/K,cacheK/V and GQA expansion. The first difference is one SDPAoutput value,with zero fallback and six verified UNFUSE_FMA CUDA units. Native also uses Flash2.8.3and five critical headers match current source bytes;this is source identity,not binary compiler-flag attestation. Step262496.0(qh04,one4090) completes CUDA block1and14-module fidelity gates,but a Native link nested inside a pre-created directory causes postprocessing FileNotFound and original JobFAILED1:0. Independent-directory array recovery completes without new GPU execution;retain the failure. QwenNorm/QKV/QKNorm and cos/sin match,one o_proj-input BF16value differs,and current post-rotationQ/Kare not sampled. A64.9MB/1115-file partial CUDA cache is copied verbatim and all SHAs verified;the separate retired Flash runtime binary is absent,so full relocatable cache support is not claimed. Single-axis262629.0 now runs on one actual4090on qh04:remove only use_fast_math,retain UNFUSE_FMA/SM89,original frozen SDPAinputs and tolerance,reuse Native/old-fast outputs,and require GPU input-transfer/own-repeat fidelity. Rebuild Flash independently without another original/full-model run. Production source is unchanged and no diagnostic earns official credit;A totals42complete/66remaining. Step262629.0(qh04,one4090) completes0:0. Frozen Q/K/V GPU transfer and own repetition are byte-exact. Retaining UNFUSE_FMA/SM89 and removing only use_fast_math reproduces the Native SDPA output byte-for-byte:the previous single FP16difference is eliminated,with zero fallback and six actual CUDA units verified without fast_math. This covers only the frozen operator,not full-model or official L2acceptance. Follow-up262675.0 actually runs on one4090on qh04,using the same profile for the original15-token complete Candidate prefill and reusing Native261037and the admitted micro gate. Exact11assets,source patch,runtime,space,quota and duplicate checks pass offline;neither Native nor originalL1is rerun. The next Qwen contract verifies nine current input-boundary SHAs against existing Native,linking current262496and Native258519;current post-rotationQ/K remain uncaptured. Preparation uses no GPU. Production source and tolerance remain unchanged,no new official credit is granted,and A totals42complete/66remaining. Step262675.0(qh04,one4090) completes0:0. With task-local UNFUSE_FMA and no use_fast_math,the original15-token full-prefill1x256000logits,33x3072saved stage outputs,and sampled first-block boundaries all match Native261037byte-for-byte. Observer fidelity,parameter fingerprints and every raw-arraySHA pass;64actual Flash hits,zero fallback and six no-fast CUDA units are verified. This supports implementing an auditable explicit extension build profile;the supported production entry has not yet been retested,so no officialL2or newL4credit is granted and old failures remain. The next classification diagnostic is restricted offline to the layer25checkpoint localVJP boundaries. The108-row,bias-free LoRA path does not meet the two dedicated Lt entry gates;other Linear paths are not thereby excluded. Without full gradient observer fidelity,only the observed graph may be localized. The sole active Step262696.0(qh04,one4090) continues the QwenBF16frozen-core fast-original fidelity and precise comparison,without Native or originalL1replay. A totals remain42complete/66remaining. Original Step262696.0(qh04,one4090) remains FAILED:the warmup output is BF16on cuda:0and reproduces262496byte-for-byte with identical Q/KNorm,but the observer expects the literal torch.bfloat16 while native Var reports bfloat16. The precise arm was not executed. Only canonical dtype identity is repaired;reuse this fast artifact and Native258611while actual one4090Step262734.0collects the missing precise arm without rerunning the admitted fast arm. Clean isolated source candidate1753e7c introduces an explicit process opt-in build profile:default official flags are retained,torch_sdpa uses UNFUSE_FMA without fast_math,actual flags bind build/cache identities,and uncontrolled backends cannot claim the opt-in. Eleven offline structure cases and layout pass;source is not yet published. Step262749.0(qh04,one4090) retests complete prefill and real epoch/readonly identity through the supported production configuration,then runs Core/Structure/Smoke,preserving each failure and exit code. Candidate C2is isolated from the existing Qwen source worktree. No new official credit;42complete/66remaining. Verified terminals: Step262734.0(qh04,one4090) matches all53,248 Qwen3 block1 attention-core outputs byte-for-byte with Native258611;this is local diagnostic coverage only. Supported-profile Step262749.0 reproduces all original15-token Nemotron prefill logits and33 saved stages from Native261037 byte-for-byte with parameter,observer,and real runtime-identity gates. Source QA then times out:Native Core130passed/1retained baseline failure/10skipped/2xfailed;Torch Core started but did not complete;Structure and Smoke were not executed. Full four-request Qwen3 Step262792.0 passes both original assertions but fails L2:98,280 values exceed pinned dtype defaults at the first13-token prefill;two requests diverge at decode step46. Classification five-arm Steps262768.0 and262807.0 complete;all2,319 archive files of262807 verify by SHA. The two observed runs differ in181 gradients;the highest sampled first difference is the layer25 q-projection LoRA-B hook-normalized cotangent G with identical module input X. Unwrapped baselines also differ,so no original-path operator is attributed. Step262822.0 uses one4090 for Qwen3 boundary localization;remaining source QA Job262833 requests oneGPU with actual Step not yet confirmed. No new official credit:42complete/66remaining. Source1753e7c is not yet published. Step262822.0 completes0:0 on qh04 with one4090:both arms exactly reproduce262792 logits,observer bytes match,399parameters match,FP32buffers remain within original tolerance,and fallback is zero. Embedding and blocks00–09 match Native258466 byte-for-byte;block index10 first differs in483values(85outside original dtype tolerance,zero outside the additional guard),with the first guard failure at block12. Actual logits_to_keep=1 and lm_head input[1,1,2560]exclude an M13 head-geometry explanation for this run. Six real CUDA compiler-metadata JSON files are retained and SHA-verified. No concrete operator is attributed and no L2 credit is added;next replay preserves the full13-token causal block10 input. SourceQA Step262833.0 runs on qh06 with one4090:the original ten-file TorchCore session passes234tests and layout passes;Structure and Smoke remain in progress. Classification parent-U/LoRA-B-G five-arm Job262859 requests oneGPU,with no confirmed Step yet. Counts remain42complete/66remaining. Step262863.0(qh04,one4090) reproduces both original block10 outputs with observer fidelity. The first identical-input/different-output boundary is self_attn.k_norm:only[0,0,7,84]in[1,13,8,128]differs by oneBF16ULP(Native-0.016357421875,Candidate-0.0162353515625). Earlier inputNorm,Qprojection/Norm,andKprojection match;the difference later reaches attention querytoken5 and the block output. Next collect actual RMSNorm reduction/rounding evidence only,no Flash/full-block replay. Classification Step262859.0(qh07,oneGPU)completes with all2207archive SHAverified;layer25parent cotangentU already differs and all112G arrays equal actual4*U byte-for-byte. Full393fidelity still fails. Step262887.0(qh06,oneGPU)binds actual layer25cuDNNbackward by parameterowner/Varid/version,without call-order inference or newTensorhooks. SourceQA Step262833.0fails:234Corepass,layoutpass,Structure1575pass/5verified old-cause failures/4skips. BothSmoke sessions execute zero tests because timeout/xdist plugins are absent during collection. Exact declared plugins now load explicitly from an A-localoverlay with offline strict-marker collection proof;Step262878.0(qh07,oneGPU)retries onlySmoke and reaches real execution. The existing Nemotron15-token last-position[1,256000]0.01criterion is met;this is not all15positions or512decode coverage. New-profile original assertions/L4 remain pending.42complete/66remaining,no new official credit. Actual GPU Step262899.0(qh04,one4090) locates width128 RMSNorm reduction grouping:36/104 means and17 inverses differ,with only one final BF16 difference. The Native precast value is a BF16 midpoint;both implementations round correctly. Task-local vec4 Step262915.0 matches existing Native means,inverses,precast values and51200 outputs over400rows;all six dtype/width controls meet unchanged tolerances. This is diagnostic only. Production fix8d551f3 is deployed separately inC3;Step262954.0(qh04,one4090)is running Native3/Torch5 and frozen-value regressions. Source publication and acceptance remain pending. Classification Step262887.0 already has a different incoming cuDNN cotangent,so the kernel is not attributed. Step262910.0 binds all28 checkpoints;layer27 returns one different BF16 value(max4.55e-13)despite identical hidden/input cotangents. Full393-gradient fidelity still fails. The formal L2 audit excludes a Native version-stack difference,but current196masks,matched updates and three-step numeric state are missing. Conditioned-reference gradient relativeL2 is approximately1.73% and forward logits maxabs0.078125;these remain diagnostic without relaxed thresholds. Both SourceSmoke262878.0 sessions time out;two Native auto-flush failure markers lack final tracebacks/completion and are not passes. Nemo262917.0 fails before CUDA because of mismatched manifest paths. V4 fixes actual cross-file guards;Step262933.0(qh07,one4090)is running same-allocation Native baseline,original Candidate assertions and new-profileL4.42complete/66remaining,no new official credit. Production regression Step262954.0(qh04,one4090)ends FAILED1:0:Native collected3,executed1,passed0. The leading#if prevented jt.code from lifting the helper,leaving illegal nested definitions in the runtime function and causing an NVCC semicolon error. No numeric comparison,Torch5 or400row/six-control validation executed. Minimal fix072edcf moves the guard inside the helper body while preserving the caller guard and reduction. IndependentC4 preserves failedC3. The actual parser lifts0functions before/3after;no-GPU NVCC compilation reproduces the old negative-control failure and passes all8 plain/fused,128/96,BF16/F32 cases. Eight legacy preprocessing cases retain the original tree without CUDA intrinsics. Production GPU regression and original QwenL2 remain pending,no new credit. Nemotron Step262933.0(qh07,one4090)is COMPLETED0:0:original pytest setup/call/teardown and default/Jinja requests with the original512token ceiling pass. Same actualUUID,2warmups+5measurements perpath give latency ratios2.23934/2.24503<=3 and peak ratio0.999136<=2;all replies match Native.324FP16 CUDA parameters and6original compilationJSON files perCandidate process are verified,fallback0. Existing bounded last-position[1,256000]L2 is reused,not recollected. Broad sourceQA remains non-green and whole-node publication reconciliation is pending. Production RMSfix072edcf Step262963.0(qh04,one4090)and classification-forward Step262959.0(qh06,one4090)are actually running. Nemotron all applicable GPU levels are accepted in the published torch_sdpa/FP16/4090 configuration:A43complete/65remaining. Original last-position L2 scope and non-green broadSourceQA remain explicit.See support/evidence/a-nemotron-scoped-gpu-accepted-20261214.en.md. Production RMS regression Step262963.0(qh04,one4090)is COMPLETED0:0:Native3/Torch5 pass without skips;production module/provider/observer means,inverses,precast values and51200outputs over400rows match Native byte-for-byte.Six independent controls meet original tolerances;all threeH96 outputs separately match old262915Candidate SHA.Fix072edcf is published on draftPR9,no core-main merge.Original missing QwenL2 continues as Candidate-only262987.0(qh04,one4090),reusing fullNative257281.Classification262959.0(qh06,one4090)passes own-reference,bare/observed,393parameter/RNG fidelity;all70arrays(19.9MB)are SHAverified.Embedding matches;decoder00 differs at358valid-token values,max.015625,but both actual pooling positions still match untildecoder01.Step262991.0(qh13,one4090)only captures actual mask/positions/RoPE and paired entry-RNG controls,under3MiB,no31boundary/BWD rerun.Source auto-flush262978.0 passes both original assertions;oldSmoke failures do not reproduce and their surrounding cause remains unresolved,broadSmoke is not green.A43complete/65remaining,no new whole-node credit. Resumption audit:Qwen262987.0(qh04,one4090)ends FAILED21:0.Original both-arm assertions pass and399parameters/onebuffer match.Original13token requests0/2 pass all10steps of numeric diagnostics and exact sequences;37token requests1/3 diverge afterdecode46,but the first numeric difference is already prefillstep0(95565dtype-diagnostic violations,maxabs.5).Admitted requests are not replayed;next localize the37token firstlayer.Classifier actualargs262991.0(qh13,one4090)is COMPLETED0:0.All32raw records/2069270B areSHAverified.Hidden/mask/cos/sin match exactly;positions have identical values with retainedNativeint64/Candidateint32 difference.Paired entry-RNG intervention controls reproduce original block/final outputs.Actual26parameterLoRA/checkpoint block0 replay263244 requests one4090 and is PENDING without a Step,no wholemodel recapture.A43complete/65remaining. ActualLoRA/checkpoint block263244.0(s1/qh04,one4090)is COMPLETED0:0.Bothbackends baseline/observed exactly reproduce originaldecoder00 with unchanged26parameter identity and realarguments.All40arrays/24993792B areSHAverified.InputNorm andQ/K/V projections match;firstdifference is twoBF16values at o_proj input,maxabs.00048828125,within existing dtype diagnostics.The projection already receives different inputs and is not attributed.Next check valid positions and actualpostRoPEQ/K/V plusSDPA boundaries.Qwen263259.0(qh04,a different single4090)is running:Native37prefill botharms strictly reproduce257281 and save38newlayers;Candidatecontinues.A43complete/65remaining,no new official credit. Step263259.0(qh04,one4090)passes bothbackends37prefill oldlogit/observer/399parameter/38layer gates;the original CPU checker endsFAILED1:0 on LongTensor/FloatTensor annotation namespace strings.The failure remains.CPU-v2 canonicalizes only those two publicannotation aliases and rejects parametername/default/maskdtype negativecontrols,keeping actualinput/cache contracts strict.Embedding matches;block00 first differs at5563values,maxabs.0078125.Next only minimalblock replay,no complete-generation recapture.Classification263286.0(qh04,one4090)is COMPLETED0:0,all62rawarrays/29263248B SHAverified,originalblock/old18/observerfidelity pass.RoPE matches and actualSDPAQKV/mask/scalars match;only2BF16outputs differ(valid1/PAD1/selected0,zero dtype-diagnostic violations).No production repair or rounding-only iteration follows.Actualprovider and taskquality/same-noise update/three-step gaps remain separate.A43complete/65remaining. Qwen37token block00 minimalreplay263324.0(qh04,one4090)is COMPLETED0:0.Both ownoriginalblock outputs,observerfidelity and11parameter pre/post gates pass.All108arrays and6actualFA compilationJSON areSHAverified,about21MB.InputNorm/QKV/QKnorm/postRoPE match.Firstdifference isSDPAoutput:logicalQKV values match;852/151552values differ,maxabs.00048828125,4dtype-diagnostic violations but0additional-guard violations.Non-tensorSDPA arguments were not captured and savedstrides belong toclones,so complete live-call equivalence is not proven.Next only capture missinglive layout/mask/scale/dropout/causal/GQA metadata and ownoutput gate,no14module/fullmodel recapture or speculative mathrepair.A43complete/65remaining.

Two original A CPU dataset/tool-message cases pass unchanged assertions with retained independent Native and actual zero-fallback Candidate. A CPU completion is14/22; GPU counts unchanged. Scope is5749 rows/columns and both original complete template strings, without model or performance claims. [Evidence](../support/evidence/a-cpu-data-template-original-20261214.en.md).

Public arange default-dtype component validated:266440.0(qh04,oneRTX4090) passes87 CUDA regressions with zero skips/errors/fallbacks;reuse Native265729.0's32 CUDA contracts and118 unique Mac CPU regressions.Source06e77be is published on a separate branch,not merged into source main.All16 structural failures reproduce on the unchanged baseline in the same environment;the full gate is not green.Original GPTQ modelL2/L4 and full-node counts remain unchanged;266543 only supplements Candidate final-state diagnostics.[Component evidence and release limits](../support/evidence/a-arange-cuda-component-terminal-266440-20261215.en.md).

GPTQ after the arange fix:266543.0(qh04,oneRTX4090) completed real block0 replay,strictly reproducing the old whole-vector SHA;all40 boundaries match reused Native264143.0 bytewise.Int64 indices,33 actual fields/seven flags,registered identity and loaded ELF hashes are recorded;108raw files/13873163bytes independently verified.Diagnostic only,no modelL2/L4 or full-node promotion.Next266615 only supplements Candidate38stages against Native264168.0.[Terminal audit](../support/evidence/a-gptq-arange-block0-terminal-266543-20261215.en.md).

GPTQ full-stage266615.0(qh13,oneRTX4090)failed an observer-count assumption:defaultauto_graph_replay1 can produce three Python traces for two external calls.Both whole vectors reproduce;the first38saved stages suggestblock1 only as a diagnostic lead.A CPU reproducer confirms the cause.The corrected observer retains the default policy and byte-checks every actual trace;no mathematics/tolerance changes.Single-GPU266800 is submitted only for the missing phase.Retain the failure and incomplete stage fidelity;no officialL2/L4/full-node promotion.[Failure and repair evidence](../support/evidence/a-gptq-full-stages-266615-terminal-20261215.en.md).

GPTQ full-stage266800.0(qh04,oneRTX4090)completes diagnostics:defaultreplay1 retained,two external calls/three internal traces;38 first and76 subsequent arrays are byte-exact,both old whole vectors reproduced,Native264168.0 reused.First mismatch:block1,733of61440FP16 elements,maxAbs0.001953125.Layer localization only,no modelL2/L4.143raw files/19580295bytes independently verified.Reported peak9.73GiB contradicts the old3GiB estimate;future equivalent full-trace entries require at least14GiB free.Scheduling only,no L4.Retain266615 and original model numerical failures.[All-trace and resource audit](../support/evidence/a-gptq-all-trace-terminal-266800-20261215.en.md).

GPTQ isolated block 1 Step 270496.0 reproduces each backend’s frozen reference byte for byte. RMSNorm and Q/K/V agree. The earliest observed difference is at the output projection (28 FP16 values). The responsible operator and original L2 remain open. [Evidence](../support/evidence/a-gptq-block1-270496-20261216.en.md).

<a id="unit-execution-math_template"></a>

#### Math / Qwen3 original templates

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/test_align/test_template/test_llm.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 3/1/0/0. Original Jittor/native batches: [PyTorch a-math15b-original-torch-20261209 · 1/0/0](#execution-a-math15b-original-torch-20261209), [Jittor a-math15b-original-jittor-20261209 · 1/0/0](#execution-a-math15b-original-jittor-20261209), [PyTorch a-qwen3-4b-original-torch-20261210 · 1/0/0](#execution-a-qwen3-4b-original-torch-20261210), [Jittor a-qwen3-4b-original-jittor-20261210 · 1/0/0](#execution-a-qwen3-4b-original-jittor-20261210), [Jittor e-ernie-jittor-original-262373 · 1/0/0](#execution-e-ernie-jittor-original-262373), [PyTorch astra2-codegeex4-native-312408 · 1/0/0](#execution-astra2-codegeex4-native-312408), [Jittor astra2-codegeex4-candidate-312409 · 1/0/0](#execution-astra2-codegeex4-candidate-312409), [PyTorch astra2-gpt-oss-native-313435 · 1/0/0](#execution-astra2-gpt-oss-native-313435). Raw logs retained privately; source links alone are not execution evidence.

Only `tests/test_align/test_template/test_llm.py::test_qwen2_5_math`: independent Native and Jittor each pass the original two-template response assertion on one RTX 4090. Exact assets, both 51-token inputs, both 128-token outputs and response texts match; candidate fallback is zero. Only original-task L1/L2 output parity is accepted; L3/L4 are source-inapplicable and default installation is not certified. See [bounded evidence](../support/evidence/a-qwen25-math15b-template-20261209.en.md). Separately, `test_qwen3` passes the original four-generation template-equality assertion on Native253416.0/Jittor253434.0, one GPU each, exact Qwen3-4B/BF16 and fallback0. Only L1 is accepted; numerical/task-quality L2 remains pending and wording differences alone are not numerical failure. See [Qwen3 bounded evidence](../support/evidence/a-qwen3-4b-template-l1-20261210.en.md).

YuFeng Guard paired single-GPU measurements completed on 255723.0 on 2026-12-11: default/Jinja latency ratios 0.799/0.795, peak allocation ratio 0.993, all 10 measured replies match Native, fallback 0. Job/Step remain FAILED1:0 because the postmeasurement comparator had a path-type error; only the offline comparator was fixed and rerun on retained reports, with no GPU replay. Acceptance covers this bounded L4 measurement only; prior L2 failure and incomplete-node status remain, with no selected-batch or full-node count change. See [paired measurements and first-error repair](../support/evidence/a-yufeng-paired-l4-20261211.en.md).

<a id="unit-execution-megatron"></a>

#### Teacher outputs and scheduling

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/megatron/test_ray_gkd.py`.

Selected CPU/host: 7; CUDA L1/L2/L3/L4: 5/5/0/3. Original Jittor/native batches: [Jittor ray-gkd-candidate-cpu4 · 4/0/0](#execution-ray-gkd-candidate-cpu4), [Jittor ray-gkd-candidate-scheduler-cpu3 · 3/0/0](#execution-ray-gkd-candidate-scheduler-cpu3), [PyTorch ray-gkd-oracle-assemble-cpu · 1/0/0](#execution-ray-gkd-oracle-assemble-cpu), [PyTorch ray-gkd-oracle-cpu5 · 4/1/0](#execution-ray-gkd-oracle-cpu5), [PyTorch ray-gkd-oracle-scheduler-cpu4 · 3/1/0](#execution-ray-gkd-oracle-scheduler-cpu4); [Jittor ray-gkd-candidate-build-cuda · 1/0/0](#execution-ray-gkd-candidate-build-cuda), [Jittor ray-gkd-candidate-cuda4 · 0/0/0](#execution-ray-gkd-candidate-cuda4), [Jittor ray-gkd-candidate-cuda4-l2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-l2), [Jittor ray-gkd-candidate-cuda4-v2 · 4/0/0](#execution-ray-gkd-candidate-cuda4-v2), [PyTorch ray-gkd-oracle-build-cuda · 1/0/0](#execution-ray-gkd-oracle-build-cuda), [PyTorch ray-gkd-oracle-cuda4 · 4/0/0](#execution-ray-gkd-oracle-cuda4), [PyTorch ray-gkd-oracle-cuda4-l2 · 4/0/0](#execution-ray-gkd-oracle-cuda4-l2). Raw logs retained privately; source links alone are not execution evidence.

Retained CUDA originals for `test_build_per_sample_teacher_output_uses_raw_input_length` were rechecked: independent native and Jittor each passed 1/1. Both output tensors were on cuda:0; all 30 scalars matched exactly and candidate fallback was zero. The original asserts raw_len=5, topk=3 shapes and labels, with no training, resume or performance requirement. L3/L4 are inapplicable to this node; no performance pass is awarded. Evidence remains limited to the historical fixed runtime and private CUDA placement observer, without certifying the current default installation or distributed training. See the [raw evidence and applicability record](../support/evidence/a-ray-build-retained-20261208.md). After raw-artifact revalidation on 2026-12-10, this node is registered once in the fully accepted inventory: A CUDA complete nodes change from35 to36. Existing L1/L2/L4 execution counts are unchanged, with no new GPU job. See the [registration evidence](../support/evidence/a-ray-build-complete-registration-20261210.en.md). Retained CUDA stages for four extract_active originals were also rechecked: traces for 29 tensors and 447 scalars are byte-identical. Three nodes retain actual outputs; the count-mismatch node retains inputs only. Its original try/except can accept its own sentinel assertion, so a green original does not independently prove that the callee raised. Three predeclared-shape L4 companion ratios were rechecked without extending them to the exception path, training or the whole row. See the [four-node evidence and limits](../support/evidence/a-ray-extract4-retained-20261209.md). No new run or aggregate count change.

CPU-only supplementation is now authorized. Reuse four original CPU collation passes from Native190689.43/Jittor190689.49:16CPU tensors exactly match shape/dtype/values with fallback0; preserve the fifth Native batch failure. A CPU acceptance grows8→12of22,10remaining; GPU43/65unchanged. [Bounded evidence](../support/evidence/a-cpu-collate4-retained-accepted-20261214.en.md).

<a id="unit-execution-align"></a>

#### Alignment loss

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/test_align/test_rlhf_loss.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 5/5/0/4. Original Jittor/native batches: [Jittor rlhf-loss-candidate · 4/0/0](#execution-rlhf-loss-candidate), [Jittor rlhf-loss-candidate-l2 · 4/0/0](#execution-rlhf-loss-candidate-l2), [PyTorch rlhf-loss-oracle · 4/0/0](#execution-rlhf-loss-oracle), [PyTorch rlhf-loss-oracle-l2 · 4/0/0](#execution-rlhf-loss-oracle-l2), [PyTorch rlhf-loss-oracle-placement · 3/0/0](#execution-rlhf-loss-oracle-placement). Raw logs retained privately; source links alone are not execution evidence.

The companion L4 result for these four parameterized nodes covers only 2×512×32000 float32/bfloat16 mean/sum synchronized forward and backward. Independent PyTorch and Jittor each used 20 warmups and 20 measured iterations. Jittor latency was 1.14×, 1.15×, 2.39× and 2.39× native (limit 3×); peak memory was 0.21×, 0.21×, 0.20× and 0.14× native (limit 2×), with zero fallback. On the same frozen inputs, all 32,768,000 gradient elements per dtype met the declared elementwise tolerance; masks, per-token log probabilities and reduced outputs also agreed. The earlier failed comparison of cancellation-sensitive gradient sums is retained; the new assessment uses the complete elementwise arrays and does not relabel that failed comparison. Performance runs used different RTX 4090 cards of the same model, while the numerical check used one card. This credits only the four bounded L4 paths; the full official unit-test row remains open. Raw reports are retained privately.

Qwen3-4B layer diagnostic256229.0(one4090) completes; each backend reproduces its old logits byte-for-byte. Embeddings agree and the first difference is block0(37-token maxabs0.015625,relativeL2 0.002858). This locates a boundary, not an operator defect or L2 acceptance; originalL1 reused,A38accepted/70remaining unchanged. See [layer-boundary evidence](../support/evidence/a-qwen3-layer-boundary-20261211.en.md).

The Native Omni image reference passed at 256447.0 (one RTX 4090, 1 passed / 0 skips), completing both default/jinja greeting and image requests with audio=True, talker and FP32 token2wav retained; all parameters were on cuda:0. Candidate execution and independent L2 remain incomplete, so level and complete-node counts do not change. See the [Native reference evidence](../support/evidence/b-omni-vision-native-reference-20261211.en.md).

Qwen3block0replay256434.0(one4090)passes both full-model reference gates,reusingNative256380.0. Warm state explains the earlier Jittor replay-gate failure,which remains preserved. First equal-input output difference is2/37888BF16elements inK RMSNorm,maxabs0.03125. PosthocFP64agrees with candidate; NativeFP32reduction/rounding still requires investigation,noL2grant. A38accepted/70remaining unchanged.

The Omni metadata fix is published and real processor/original-image preprocessing passed. Step256664.1 (one RTX4090) loaded all five shards, then stopped because five thinker parameters were FP32 instead of BF16; inference had not started. Original assertions and the dtype gate remain intact; candidate L1/L2 and complete-node counts are unchanged. See [frontend components and failure boundary](../support/evidence/b-omni-frontend-components-20261212.en.md).

Qwen3K RMSNormNative256662.0/Jittor256672.0actual internals pass original gates:criticalmean/inverse differ1FP32ULP,BF16midpoint rounding gives two output differences;noRMSNormpatch.NativeSiLU256686.0same-input comparison identifies extra rounding in warmed module shortcuts;minimal public dispatch repair is in regression,noL2grant.See[actual operator evidence](../support/evidence/a-qwen3-knorm-internals-20261212.en.md).

Omni passed 15 construction-dtype, 12 delegate-placement, and 13 cat-placement component cases, each on one RTX 4090 with zero skips/fallbacks. Original image cases 257912.4 and 258313.4 still fail at distinct device boundaries, with assertions retained and no official or complete-node count increase. See [component acceptance and original-case boundary](../support/evidence/b-omni-placement-components-20261212.en.md).

Omni Step 258356.4 passed original image-case L1 (one RTX 4090, 1 passed / 0 skips, zero fallbacks). All four default/jinja input and generated sequences match Native 256447.0 token by token. Original dtypes, audio/talker/token2wav, configuration and assertions remain intact. This historical L1 was followed by L2 and full acceptance for the isolated configuration in 313090.0. The default installation remains unverified. See [original-case L1 evidence](../support/evidence/b-omni-vision-original-l1-20261212.en.md).

December12 localization: cuDNN support-probe RNG side effects are repaired with four CUDA regressions passed; three unprofiled real-training controls still show gradient repeat differences. Qwen3 first difference is three BF16 SDPA values; all12 Native layout controls reproduce Native, excluding layout alone. Classification/Qwen3 L2 remain open, complete42/remaining66 unchanged. See [staged evidence](../support/evidence/a-operator-localization-20261212.en.md).

InternVL3.5-HF passes30 antialias contracts/38 outputs and gradients; original five-patch processor258711.2 matches Native bitwise. Original258711.3 still fails the SDK/HF text assertion. Component evidence grants no official pass or count increase. See [staged evidence](../support/evidence/b-hf-antialias-stages-20261212.en.md).

PIL factory placement is repaired: Native258957.2 and candidate258957.3 pass12 contracts each; all five original SDK/HF pixel routes258957.4 match Native bitwise. Original258957.5 still fails text equality; official and complete-node counts stay unchanged. See [repair and boundaries](../support/evidence/b-hf-pil-factory-stages-20261212.en.md).

Qwen3 Native Flash versus Candidate cuDNN provider selection is verified: forced-cuDNN Native matches all53248Candidate values, without replacing the original reference. The Jittor Flash BF16 bridge warmup still differs in49017values and has not passed. See[continuing first-error evidence](../support/evidence/a-operator-localization-20261212.en.md).

259111.0 isolates a Flash external-boundary layout bug: input contiguity alone reduces49017differences to1with unchanged logical inputs. The BF16 residual and failed L2 remain; public-boundary repair is under validation in259191.0.

BF16 LayerNorm repeatability is repaired: six core specifications259199.1 and two actual norms259199.2 pass. Layer259199.4 is stable but still has four elements outside original tolerance; official259210.1 still fails text equality. Official counts stay unchanged. See [repair and boundaries](../support/evidence/b-hf-bf16-layernorm-stages-20261212.en.md).

HF original259309.5 passes SDK/HF text equality (one GPU,one pass/no skips,zero fallbacks),adding only candidate L1. Repetitive candidate text still differs from Native;numerical L2 and complete acceptance remain open. See [consistency L1 and boundaries](../support/evidence/b-hf-original-consistency-l1-20261212.en.md).

BF16 LayerNorm arithmetic alignment passes five public regressions259567.1,eight bitwise-Native actual Norm calls259567.2 and original tolerance for actual vision block11 in259567.4. Whole-model L2/default installation remain open; official counts are unchanged. See [stages and boundaries](../support/evidence/b-hf-bf16-welford-stages-20261212.en.md).

FA2 precision stages: all9 actual attention arrays are bitwise Native259819.1/.2; fixed-Native-embedding full24encoder is bitwise Native259895.2; actual original-input projector259949.2 meets.01/.01. Originalpixelvision still fails and wholemodelL2/defaultinstall remain open. No official count promotion. [Stages and limits](../support/evidence/b-hf-fa2-encoder-projector-stages-20261213.en.md).

The A146 original `tests/test_align/test_template/test_llm.py::test_qwen2_5` usesQwen/Qwen2.5-7B-Instruct-1M. A bounded offline audit of17target cache paths and small manifests did not establish complete exact1M assets; existing ordinary7B assets/revision cannot substitute. This does not prove global absence. Original seed42,batch1 perrequest,max_tokens128,temperature0 and fourSwift/Jinja requests compare finalresponses;dtype/attention/revision are not explicit,so BF16 is not claimed without the exactconfig. Recovery requires revision-bound fullshards/tokenizer/config SHAs,setup/runtime and actualmemory validation. No large download,GPU pass,officialskip or invented performance threshold is added.



CUDA13 new-core stages: device admission260853.0/260866.0; actual Norm4096 is bitwise Native twice and final Linear meets original.01/.01 twice in260853.3; original-pixel patch Conv meets original tolerance twice in260866.1; all nine actual first-layer attention arrays are bitwise Native with fresh CUDA13 FA2 in260874.0. Each uses one RTX4090 with zero fallbacks. Full-vision260877.0 stops at original-list-size Conv construction before numerical execution. Components grant no whole-model L2; default installation and complete-node acceptance remain open, with official counts unchanged. [Stages and limits](../support/evidence/b-hf-native13-components-20261213.en.md).

F-group Qwen2.5-Omni original audio node: the 128-token configuration, two audio requests and response==response2 assertion are unchanged. Independent native L1 Step260902.0 and Jittor L2 Step261041.0 each passed the original JUnit on one RTX4090; Jittor peak allocated memory was 22,416,923,136 bytes. The private compatibility entry changes only the audio-pool result to a non-in-place transpose. Earlier failure remains recorded. Training L3 and performance L4 are outside the original test requirements; no default-installation claim. [Paired evidence](../support/evidence/f-omni-audio-original-cuda-20261213.en.md).

InternVL3-1B-hf node262271.2 adds bounded L1 only: original pytest1pass/0skip, but both SDK/HF replies are empty while Native248972.0 is nonempty. Job/Step FAILED is retained for the post-pytest private UUID read. Fallback0/same core follow the pre-error line84 assertion control flow, without a fabricated runtime receipt or unknown FA2 total. All733 original BF16 parameter values are checked; no L2,quality,complete-node or default-installation acceptance. [Original and failure boundary](../support/evidence/b-internvl3-hf-original-l1-20261213.en.md).

262353.1 adds InternVL3.5 vision components only:436 original BF16 parameter values checked;24encoder layers+original model.layernorm postprocessing on sealed Native embeddings match Native259411.1 bytewise twice over5,248,000 elements including signed zero. Original pixels still produce2,562,698 out-of-tolerance values/max57.375 twice; no full-model L2. Actual FA2 total96hits,singlecurrentcore,fallback0; default route/install uncertified,no projector/language/generation,no level or full-node increment. [Conditional stage and failure boundary](../support/evidence/b-hf-encoder24-conditional-stage-20261213.en.md).

DC original component tests262624.0 pass9/skip0 on one RTX4090: six Torch-compatibility construction/image-boundary cases, two native Jittor LayerNorm cases with TorchFacade inactive, and one BF16/head64 FA2 forward/backward case; fallback0 after each group. FA2 rebuilt through current SRC; runtime ELF/build metadata are not preserved and cache reuse is not certified. No official level/full-node increment or default-install/stock-baseline/whole-core certification. See [bounded component evidence](../support/evidence/b-dc-missing-components-20261214.en.md).

HF3.5 original-pixel vision stage262800.0(oneRTX4090) uses explicit public benchmark=False,underlying-1→0:full24encoder+original model.layernorm matches Native259411.1 bytewise twice,each10,496,000B BF16 including signedzero;436 original parameter values/fivetiles retained,48FA2hits/fallback0. Old-default262353 retains2,562,698outside/max57.375;default policy remains unrepaired.No projector/language/generation,official wholemodelL2,count/default-install/core-release promotion.[Bounded stage and policy](../support/evidence/b-hf-pixels-vision24-benchmark0-stage-20261214.en.md).

Public Conv default-policy stage262862.0(oneRTX4090): no explicit benchmark setter,unchanged Torch=False/Native=-1,actual Conv policy0. Original five tiles,436 actual BF16 parameters,full vision24+final LayerNorm match Native259411.1 bytewise twice,each10,496,000B,48FA2hits/fallback0. Historical default failure and explicit-setter stage retained;no projector/language/generation,wholemodelL2,count,default-install or core-pin promotion.[Stage evidence](../support/evidence/b-conv-owner-default-vision-stage-20261214.en.md).

After the meta-factory repair, HF3.5 full original generation control262960.0(oneRTX4090) matches Native text,753actual parameters verified/fallback0; full numeric remains missing. HF3 observer controls and numeric capture263001.0(oneRTX4090) complete:733parameters/RoPE32 bits verified,initial prefill passes.01/.01,but firstdecode58311/151674logits fail,maxAbs0.314453125;inputtokens diverge fromcall44. FullL2 remains failed,no level/fullnode/default-install promotion.[Stages and first mismatch](../support/evidence/b-hf-meta-generation-stage-20261214.en.md).

HF3 original-config fullL2 passes:263720.0(qh07/oneRTX4090),SDK/HF90full-vocabulary logits and actual input trajectories each bitwise match reusedNative263001.0;733parameters/RoPE32 and complete-generation/return controls pass,fallback0. Add one exact-nodeL2 only;retain old failures,no full-node/default-install promotion.[Acceptance and limits](../support/evidence/b-internvl3-hf-original-l2-20261214.en.md).

InternVL3.5-HF original-config fullL2 passes:265176.0(qh06/oneRTX4090),SDK/HF87full-vocabulary logits and actual inputs each match Native263935.0,maxabs0;753parameters and complete-generation/return controls pass,fallback0. Add only this nodeL2;core publication/default install remain pending.[Acceptance and limits](../support/evidence/b-internvl35-hf-original-l2-20261215.en.md).

Core release gates pass and merge into Jittor cuda306c1567(PR11): final normalTorchCPU smoke5325passed/2309skipped,zero unexplained skips;structure1588passed,CLI86passed;reuse unaffected native phases and265251.0 single4090core/device contracts. All76files read back identically;compat packages rebuilt/audited. Core release only,no official-level/full-node/default-install promotion;laterFA2/CUB repairs remain separate.[Release scope/evidence](../support/evidence/b-core-foundation-release-gates-20261215.en.md).

CUB CCCL3 corePR12 published/read back: original CUB class265477.0(one4090)passes8/skip0; final CPU core/structure/package gates pass. Same-Step private eager fullMini4B generation/541parameter controls pass,but all12original numeric vectors fail. RetainFAILED2:0;no official-level/full-node/default-install promotion.[Component/release limits](../support/evidence/b-cub-cccl3-component-release-20261215.en.md).

Short CUDA softmax forward and empty-launch guards are published in core PR14:266468.0(one4090)passes107 original regressions/24empty routes;44 independent forward outputs and84,050,000original probabilities are bitwise equal,as are16 first-layer boundaries conditioned on Native input.The aggregate remainsFAILED1:0(16BF16gradient failures);266603.0still fails all12whole-model vectors.No official/full-node/L4 promotion.[Component and failure limits](../support/evidence/b-short-softmax-forward-component-20261215.en.md).

BF16 register softmax backward is published in core PR15:266828.0(one4090)COMPLETED0:0;44gradient regressions/12long-ILP checks/44independent Native pairs pass,21gradients bitwise;original budgets unchanged.Earlier failures remain;all12whole-model vectors still fail.No official/full-node promotion.[Bounded backward acceptance](../support/evidence/b-softmax-backward-component-20261215.en.md).

Mini4B default-configuration revalidation268644.0(qh07,oneRTX4090) passes the original function1P0skip and all four full generations; this only supplements existing L1. Source tree56ccac1 remains unpublished, not an installable commit. Complete L2 and aggregate counts are unchanged. See [revalidation evidence](../support/evidence/b-mini4b-phi3-original-l1-20261210.en.md).

The bounded explicit-SRC FA2 component is published at core cuda0d92c923: reuse two formal component nodes and eight forward geometries across three phases in268806.0. No complete Swift node, unique L1 or default-install credit is added. See [bounded publication](../support/evidence/b-fa2-bounded-src-publication-20261216.en.md). LoRA268833.0 matches only training-entry inputs; first dropout268875.0 fails numerically. Existing L1 and incomplete numerical stages remain unchanged. See [diagnostic](../support/evidence/b-lora-firstbatch-firstdropout-diagnostic-20261216.en.md).

LoRA 269539.0 (one RTX 4090) passes only the first-dropout model prefix, reusing Native 268875.0 with seven bitwise-equal raw arrays. Optimizer updates remain zero; complete training and merge/export are unaccepted, previous failures remain, and no complete-node or level counts increase. Experimental core publication is pending. See [prefix evidence](../support/evidence/b-lora-firstdropout-prefix-accepted-20261216.en.md).

LoRA Native269884.0 (one RTX 4090) qualifies only the first-update reference through independent raw audit and three own controls: all336 gradients/Adam states, actual LR1e-4 to5e-5. The candidate has not executed this stage; step two, full training and merge/export remain unaccepted, with no new complete-node or L2/L3/L4 credit. See [reference evidence](../support/evidence/b-lora-native-firstupdate-reference-20261216.en.md).

Bounded NoInit/CPU MT/contiguousFP32 CUDA Dropout source merged via corePR19 at ece4bfbc079a8f5e2b2c6b0b827ae1625b115234, with42-file remote readback and four-package validation. Prefix scope is unchanged; original smoke failures and targeted revalidation remain separate. Default pins remain4b92e2e: no new complete node/L2/L3/L4/default-install credit. See [source publication](../support/evidence/b-lora-noinit-mt-dropout-core-published-20261216.en.md).

Mini4B 270550.0 (one RTX4090) completes original four calls/JUnit1P0skip but records only an actual layout7 diagnostic packet, distinct from synthetic270133/layout0. Forced clone+sync changes fusion; all five roles lack independent pre-sync raw records/value bits are UNKNOWN; only V/bias lacked resident storage, so post-sync equality grants no plain fidelity. Seed42 is source-bound without extra RNGstate. Reuse existing L1; no new official node/L2/denominator or root-cause exclusion. See [actual layout and limits](../support/evidence/b-mini4b-actual-layout7-diagnostic-20261216.en.md).

<a id="unit-execution-train"></a>

#### Training, loss and sampling

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/train/test_pt.py; tests/train/test_rlsd_reweight.py; tests/train/test_sdar_loss.py; tests/train/test_sft.py; tests/train/test_vllm_importance_sampling_basic.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 34/33/8/8. Original Jittor/native batches: [Jittor full-sft-minimal-candidate-v1-official · 1/0/0](#execution-full-sft-minimal-candidate-v1-official), [PyTorch full-sft-minimal-native-v1-junit · 1/0/0](#execution-full-sft-minimal-native-v1-junit), [Jittor importance-candidate · 16/0/0](#execution-importance-candidate), [PyTorch importance-oracle · 16/0/0](#execution-importance-oracle), [Jittor lora-sft-minimal-candidate-v1-official · 1/0/0](#execution-lora-sft-minimal-candidate-v1-official), [PyTorch lora-sft-minimal-native-v1-junit · 1/0/0](#execution-lora-sft-minimal-native-v1-junit), [Jittor pretrain-minimal-candidate-v1-official · 0/1/0](#execution-pretrain-minimal-candidate-v1-official), [Jittor pretrain-minimal-candidate-v2-official · 1/0/0](#execution-pretrain-minimal-candidate-v2-official), [Jittor pretrain-minimal-candidate-v3-official · 1/0/0](#execution-pretrain-minimal-candidate-v3-official), [PyTorch pretrain-minimal-native-junit · 0/1/0](#execution-pretrain-minimal-native-junit), [PyTorch pretrain-minimal-native-v2-junit · 0/1/0](#execution-pretrain-minimal-native-v2-junit), [PyTorch pretrain-minimal-native-v3-junit · 1/0/0](#execution-pretrain-minimal-native-v3-junit), [Jittor rlsd-candidate · 7/0/0](#execution-rlsd-candidate), [Jittor rlsd-candidate-l2 · 7/0/0](#execution-rlsd-candidate-l2), [PyTorch rlsd-oracle · 7/0/0](#execution-rlsd-oracle), [PyTorch rlsd-oracle-l2 · 7/0/0](#execution-rlsd-oracle-l2), [Jittor sdar-candidate · 9/0/0](#execution-sdar-candidate), [Jittor sdar-candidate-l2 · 8/1/0](#execution-sdar-candidate-l2), [Jittor sdar-candidate-l2-v2 · 9/0/0](#execution-sdar-candidate-l2-v2), [PyTorch sdar-oracle · 9/0/0](#execution-sdar-oracle), [PyTorch sdar-oracle-l2 · 9/0/0](#execution-sdar-oracle-l2), [PyTorch sdar-oracle-l2-v2 · 9/0/0](#execution-sdar-oracle-l2-v2), [Jittor a-sdar-two-returns-jittor-cuda-20261210 · 2/0/0](#execution-a-sdar-two-returns-jittor-cuda-20261210), [PyTorch a-sdar-three-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-torch-cuda-20261210), [Jittor a-sdar-three-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-three-returns-jittor-cuda-20261210), [PyTorch a-sdar-beta-modes-returns-torch-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-torch-cuda-20261210), [Jittor a-sdar-beta-modes-returns-jittor-cuda-20261210 · 3/0/0](#execution-a-sdar-beta-modes-returns-jittor-cuda-20261210), [Jittor c-pt-original-matched-l2-258905 · 1/0/0](#execution-c-pt-original-matched-l2-258905), [Jittor c-sft-original-matched-l2-258905 · 1/0/0](#execution-c-sft-original-matched-l2-258905), [PyTorch astra3-pt-mllm-native-20261223 · 1/0/0](#execution-astra3-pt-mllm-native-20261223), [PyTorch astra3-streaming16-reused-train-20261223 · 1/0/0](#execution-astra3-streaming16-reused-train-20261223), [PyTorch astra2-moe-native-312933 · 1/0/0](#execution-astra2-moe-native-312933), [PyTorch astra2-streaming-native-ce128-313664 · 1/0/0](#execution-astra2-streaming-native-ce128-313664). Raw logs retained privately; source links alone are not execution evidence.

The companion L4 result for `tests/train/test_sdar_loss.py::test_grad_only_through_student` covers only a 64×2048 float32, token-mean synchronized forward and backward path. Two alternating independent PyTorch/Jittor comparisons on the same RTX 4090 pass the frozen criteria: latency is 2.70× and 2.61× native (limit 3×), peak allocated memory is 0.64× native (limit 2×), loss, metrics and student gradients agree, teacher gradients are absent, and Jittor fallback is zero. An earlier cross-device latency result of 3.07× exceeded the limit and remains a recorded failure. This same-device result credits only this path's L4; it does not extend to other SDAR paths or the full unit row. Raw reports are retained privately. Independent same-card default-beta5 and beta1 comparisons also meet their frozen latency and memory limits; see the [two bounded performance records](../support/evidence/a-sdar-beta5-beta1-20261208.en.md) for exact configurations and scope. This addition does not change aggregate counts. Retained CUDA L1/L2 for 16 importance sampling originals were rechecked per node: values, shapes, dtypes and devices agree for 60 tensors (265 tensor scalars) and 15 metric scalars, with zero candidate fallback. The threshold node uses its separately repaired record; the earlier bool.sum dtype failure is preserved. The file tests only local MockGRPOTrainer/MockAccelerator and metrics, without importing a production vLLM engine. L3/L4 are inapplicable to this node set; this grants no production vLLM, training or performance support. See the [bounded 16-node evidence](../support/evidence/a-importance16-retained-20261208.md). No replay or aggregate count change. Retained original L1/L2 for seven RLSD and nine SDAR nodes were rechecked from saved CUDA tensors and gradients: all 88 tensors satisfy the original frozen tolerances and masks, without replaying passed originals. Each node retains only its recorded bounded L4 or source-backed inapplicability. The old large-input SDAR seq-sum gradient-norm failure remains separate; no complete numerical pass for that large input is granted. See the [16 original nodes and companion-stage boundaries](../support/evidence/a-loss16-retained-20261208.md). Aggregate counts are unchanged.

December 9 audit: two classification originals completed raw JUnit, saving and inference, but checkpoints prove parameter updates stalled in the tail. Complete-training L3 is withheld; original execution facts and prior records remain retained, with no pass-count increase. See the [classification update-stall audit](../support/evidence/a-cls-training-update-stall-20261209.md).

Subsequent repair: only `tests/train/test_cls.py::test_mllm` completes 62 real updates in `251685.0`; all 337 optimizer states advance through 62, all 337 adapters change between checkpoints 50/62, five final inference results complete, and fallback is zero. Reusing the public single-worker prefetch fix grants only L1/L3 under the pinned runtime. Historical stalls and test_llm gaps remain; L2/L4 and default dependencies are not certified. The complete structure gate still has six failures. See the [repaired-original evidence](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.en.md).

December 9 formal retests: classification `251900.0` passes the original pytest, with all 393 states advancing through 248, five matching checkpoints, 393 changed adapters and 20 actual CUDA inference calls; its full-update defect is closed. Original two-step LoRA SFT `251923.0` passes with all 336 states through two, actual CUDA state loading, 336 changed adapters and one original generation. Only task-local L1/L3 are granted. L2/default dependencies remain uncertified; durations/memory are not L4. Earlier failures, the observer failure and diagnostics remain. See [complete classification updates](../support/evidence/a-cls-llm-prefetch-fixed-20261209.en.md) and [two-step LoRA SFT](../support/evidence/a-lora-sft-minimal-state-20261209.en.md).

December 10 completes the returned metrics for `test_zero_gap_gives_zero_loss` and `test_higher_beta_sharpens_gate`: all three actual losses and twelve metrics match independent Native (prefrozen atol=rtol=1e-5; measured maximum absolute difference zero), with matched inputs/devices, original assertions passed and candidate fallback zero. Native subsequent-preflight and initial observer-device-guard failures remain failures. Only two fully accepted CUDA nodes are added; existing L1/tensor-L2 level counts are not duplicated. L3/L4 are source-inapplicable. See [complete return evidence](../support/evidence/a-sdar-two-return-metrics-20261210.en.md).

The same day, three SDAR token-mean/gate/key originals receive actual-return evidence: Native/Jittor253671.0 on one shared card each pass3cases; 3loss/12metrics maximum absolute difference 0, exact retained inputs and fallback0. Existing level/complete-node counts stay unchanged; historical L4 retains its source scope. See [three-return evidence](../support/evidence/a-sdar-three-return-metrics-20261210.en.md).

The same day, three SDAR beta5/beta1 and beta3 aggregation originals receive actual-return evidence: Native/Jittor253799.0 on one shared card each pass3cases; 5loss/20metrics maximum absolute difference 0, exact retained inputs and fallback0. Existing level/complete-node counts stay unchanged; historical L4 retains its source scope. See [beta/mode return evidence](../support/evidence/a-sdar-beta-modes-return-metrics-20261210.en.md).

The 2026-12-11 A146 execution queue records 15 deferred incomplete entries, reuses accepted stages and pauses CPU-only supplements. The remaining 57 entries require per-node prerequisite checks before execution. The 146 identifiers include five collection-pending entries; the 141 collected A nodes and acceptance counts remain unchanged. See the [repository queue and recovery conditions](../support/evidence/a-deferred-gpu-queue-20261211.en.md). A no-GPU collection preflight was executed for the five Megatron exports; it failed on the missing megatron module with zero nodes collected. Denominators and acceptance counts remain unchanged.

December11 same-version bounded SDAR beta5/beta1 L4 completes in256106.0(one4090): originalSwiftff512877/source2661 andCore20a, latency ratios2.692/2.745, peak ratio0.644, original loss/metrics/gradient-summary comparisons pass and fallback0. Earlier optimized-source L4 remains separate; no complete-node count increase. See [same-version paired evidence](../support/evidence/a-sdar-current-paired-l4-20261211.en.md).

SDAR seq-sum full-gradient diagnostic256155.0(one4090) saves all131072gradients and actual masks, byte-identical across backends. The legacy norm assertion still fails; Native CPU replay exactly reproduces its postprocessing float32 statistic. Job remains FAILED1:0; no official level/complete-node credit and no SDAR math/tolerance change. See [complete-gradient first-error evidence](../support/evidence/a-sdar-full-gradient-first-error-20261211.en.md).

A complete-stage audit accepts only the default-beta5/beta1 SDAR originals in the recorded configuration: current-originalL1/L2 from253799.0 and same-sourceL4 from256106.0; original inputs/loss require no gradients andL3 is source-inapplicable. A completeCUDA36to38,incomplete applicableGPU72to70; no duplicate level increment and no acceptance for256155diagnosis. See [two-original complete acceptance](../support/evidence/a-sdar-beta5-beta1-complete-20261211.en.md).

December12 threeSDARtoken-mean/gate/metric-key originals complete boundedL4in256682.0(one4090,source2661/Core20a):latency2.3853×,peak0.64354×,original numerics pass/fallback0.Reuse253671.0L1/L2,L3source-inapplicable.A38→41,remaining70→67without duplicate level counts.See[complete evidence](../support/evidence/a-sdar-three-complete-20261212.en.md).

December12 beta3aggregation complete-stage audit reuses253799.0originals and acceptedseq-mode performance. All131072actual gradients/masks saved in256155.0are byte-identical;independent analytic maxerror3.59e-10meets unchanged tolerance. Old normFAIL/JobFAILED1:0remain;independent full-value review closes quality,no newGPU/L4.A41→42,remaining67→66.See[stage evidence](../support/evidence/a-sdar-modes-complete-20261212.en.md).

GroupAcollection correction:noGPUreproduction proves generate wrappers lost signatures,hidingSwiftuse_model_defaults=Falseand changingQwen3originalgreedyto model sampling defaults.Affected failures cannot establish production-original regression.Old records remain;preserve signatures/verify effective mode before collecting missing phases.Guard256940.0directrawforward retains103516logits outside originaltolerance;L1/L4reused.Complete42/remaining66unchanged.See[journal/correction](../support/evidence/a-gpu-unit-runtime-journal-20261212.en.md).

Corrected effective-greedy257281.0(one4090) passes original Native/Jittor assertions and Candidate observer/control fidelity. All399parameters match; first13tokenprefill still fails diagnostic numerical bounds (87418/151936,maxabs0.3125), and later prefixes diverge. JobFAILED21:0/noL2ornewcounts; complete42/remaining66. See[actual-mode reference](../support/evidence/a-qwen3-greedy-reference-20261212.en.md).

December12 localization: cuDNN support-probe RNG side effects are repaired with four CUDA regressions passed; three unprofiled real-training controls still show gradient repeat differences. Qwen3 first difference is three BF16 SDPA values; all12 Native layout controls reproduce Native, excluding layout alone. Classification/Qwen3 L2 remain open, complete42/remaining66 unchanged. See [staged evidence](../support/evidence/a-operator-localization-20261212.en.md).

A follow-up: the Native frozen-mask self-check reproduced995 records exactly; real2×2 CE differs under AMP in forward and gradients, and public FP32 arithmetic protection is under validation. Complete structure:1575passed/5failed/4skipped, no full-library certification.42complete/66remaining are unchanged.

The public CE opmath guard passes24scoped CUDA diagnostics in259153.0; official L2 remains open. 259191.0 ended TIMEOUT with its scoped regressions passed. Descendant566fd88 in259392.0 passes8CUDAsoftmax regressions, CPU nativeCE1pass and TorchCUDA Core231pass; structure collection failed because the external runner cwd cannot resolve benchmarks.asv (1573collected/0executed); next publicCE bridge Job259475 requests1GPU and is pendingPriority without an actualStep. Native publicCE AMP uses narrow log-softmax/FP32NLL; new compatibility bridge is prepared, not accepted. Draft sourcePRs6/7 are unmerged;42complete/66remaining unchanged.

259475.0(one4090) completes96publicCUDAAMP CE loss/dtype/full-input-gradient/shape comparisons and3source regressions,allpass,zero fallback;draftPR8 is unmerged. Real393parameter firstmicrostep259544.0(qh04,oneGPU) is running;accepted248step L1/L3 is reused. Diagnostics do not grant officialL2;42complete/66remaining unchanged.

<a id="c-training-originals-l2-20261212"></a>

C PT/SFT originals pass complete L2 and all12SFT inference calls in258905.3/.4, one RTX4090 each, fallback0. Actual source702 is related by explicit source/AST equivalence to published core `bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721` release0be, not a claimed0be GPU rerun. Bounded CPU qualification: native259526.1, focus259591.1, Torch.2, structure.4, packaging.6. Retain2hostcpp.7failures and reuse255417.3 only for identical headers/unchanged functions. Failed smoke/cancelled.45 and KI-TEST-020 remain. This acceptance registration addsC35/L2+2, preserving latest B L1=129,82historical rows/performance and all other groups. Downstream publication is verified by the main commit containing this evidence; no all-framework-green, default-installation or full-library claim. See [evidence](../support/evidence/c-training-originals-l2-20261212.en.md).

259544.0 retainsFAILED1:0:realgradient fidelity incomplete(206/393byteexact),same-mask model logits differ0.0625;CE on sameinputs is aligned.Exactaa853 TorchCUDA Core234pass,structure1575pass/5baselinefail/4skip.Next original-shape head boundary259756.0(qh04,oneGPU) runs,Native model/full108rowGEMM reproduced.Official42complete/66remaining unchanged.

259865.0(qh04,one4090) completed0:0,fallback0. Both backends reproduced retained model logits/loss. All731 active parameter names,dtypes,shapes and byte fingerprints match. Embedding and first RMSNorm input/output match; the first valid-token difference is decoder block0 output:105616/135168 values differ,max0.125. Selected positions53/33 reuse the pooling rule proven in259756. RoPE inv_freq differs by one F32 ULP at index37(2.91e-11); causality is unproven and no buffer was replaced. Each backend retained32 boundaries/about10.6MB,with no backward or optimizer update. Next require a minimal block replay to reproduce its own retained result before operator localization. No officialL2 credit;42complete/66remaining unchanged. [operator evidence](../support/evidence/a-operator-localization-20261212.en.md).

259936.0(qh08,one4090) endedFAILED1:0. Native reproduced the retained block0 and captured25 faithful boundaries/about12.2MB. Candidate also reproduced its block0,but automatic GraphReplay warmup/capture repeated child hooks during the observed second call,violating the observer’s single-call assertion. No cross-backend submodule conclusion was obtained. Job259996 requestsoneGPU,pendingPriority without an actualStep,and captures Candidate only;Native259936.0 is reused. Version2 adds only a root output hook matching259865 decoder observation;global replay flags,production math and tolerances are unchanged. Both fidelity hardgates remain.42complete/66remaining unchanged.

259996.0(qh04,one4090) completed with fallback0,reusing Native259936.0;each block and observed replay exactly reproduced its retained result. First difference is Q projection:50809/135168 valid values,max0.5;K7209/22528,max2;V12321/22528,max0.03125. Earlier norm input/output,RoPE cos/sin,mask and positions match bytewise.260055.0(qh04,one4090) reproduced all three original linears on both backends. No-bias GEMM SHA matches across backends;Candidate BF16 GEMM followed by bias exactly matches all three Native default SHA. NativeTrue→False→True restored all defaults;False also changes no-bias GEMM,so this is no universal bias-rounding rule. Fixed Native git70d99e9 and loaded cuBLAS13.1.0 are recorded;default references/assertions/tolerances remain. Job260107 requestsoneGPU for unchanged-default native BLAS/Lt API logs;last observed pendingPriority,noactualStep. No production math change or officialL2 credit;42complete/66remaining unchanged.

260107.0(qh07,one4090,31seconds for scheduling only) completed with all three retained defaultQKV SHA reproduced. Actual cuBLASLt logs show1MiBworkspace,COMPUTE_32F,BIASepilogue andalgo21:QsplitK2,K/VsplitK16,allOUTPUT_TYPEreduction. About25KB of logs do not establish physical kernel counts. CurrentJittor records splitK1/no such reduction. Next task-local single-heuristic/workspace/reduction controls leave production source,original references and acceptance unchanged. ModernBERT6files/JD assets are verified,but original248updates/fivecheckpoint pressure and both-backend rawstorage budgets remain unqualified;largeoutputs stay deferred with prior review boundary preserved. No OOM,unsupported,officialskip or pass credit;42complete/66remaining unchanged.

260221.0 (qh08, one RTX4090) completed the task-local first-heuristic control: all three retained Candidate projections reproduced first; requesting one vendor heuristic within the recorded Native 1MiB budget then made all221184 Q/K/V values SHA-identical to original Native260055, with zero numerical difference and zero internal/backend fallbacks. Recorded algorithm21 used split-K2 forQ and16 forK/V, reduction value4, and663552 workspace bytes each. Attribute-query and preference-setter return statuses were not separately captured; this limitation remains and does not imply complete preference/runtime equivalence. Raw arrays total884736 bytes; elapsed time is scheduling-only. The shared fix still requires full gradients and checkpoint recomputation validation. No officialL2 is awarded;42complete/66remaining.

260275.0 (qh04, one RTX4090) ended FAILED1:0. Shared candidate07b05bb made all three real Q/K/V projections SHA-identical to Native, fallback0. New CUDA regressions reported3passed/1failed/0skipped: checkpoint recomputation, backend-policy switching and warm-module graph recapture passed. The first error was the single-row bias gradient:64/64 values differed,max_abs1.125 versus expected1. The cause is not yet assigned to raw folded BGRADB, the wrapper or readback. Real Trainer and later Core/native graph-replay gates did not start.260328 retains the source and isolates rows1/32 folded/unfolded/public-F backward, requesting one GPU; currently Priority-pending with no actual Step. Failures remain and passed stages are reused. No officialL2 is awarded;42complete/66remaining.

260328.0 (qh04,one RTX4090) completed0:0 on unchanged07b05bb. Both direct folded repetitions and unfolded dW/db matched exact mathematical references forrows1/32. Public-F backward retained only the rows1db defect(max1.125);dx/dW were correct,and rows32 was entirelycorrect. Explicit device synchronization limits timing/lifecycle conclusions;this does not assign the cause toBGRADB. Readonly helper260328.1 allocated0GPUs;actual mapped libcublas/Lt.so.12 SHAs match the installed12.2.5.6 wheel RECORD,distinct from Native13.1. The823516825-byte matching cache is an asset only.260346 requests1GPU to observe actualg layout/dtype,returneddb andleafhandoff;passed projections/three regressions are reused. No officialL2;42complete/66remaining.
 260346.0 (qh04, one RTX4090) completed0:0, but the cold public-backward replay reproduced output/dx/dW SHAs with a correct all-one db: failure not reproduced, no repair claim. That entry omitted the retained260328 ordering of two folded calls followed by one unfolded call; callback metadata was not captured and old failures remain.260388 restores this ordering and live references on unchanged07b05bb, requesting oneGPU, currently Resources-pending without an actualStep. Full four-output SHA fidelity must precede boundary interpretation. Passed projections/three regressions are reused;42complete/66remaining, no official credit. 260388.0 (qh04,one RTX4090) completed0:0. Restoring original warmup ordering reproduced all four retained260328 baseline SHAs,including bad db. The callback observer did not preserve full SHA fidelity,so returned-boundary causality is not interpreted. However,both raw folded calls in the second primer were already wrong before installing the callback observer,while unfolded remained correct;the wrapper-only explanation is excluded. Raw tensors total132864 bytes,fallback0,and production07b05bb is unchanged. Next is task-local API-status/write-extent diagnosis;no officialL2,42complete/66remaining. 260421.0 (qh04,one RTX4090) completed0:0 after reproducing all four retained baseline SHAs. In task-local sentinel controls,K=1 algorithm12 twice returned success with exact dW and zero CUDA/API errors,but all64db lanes retained sentinel: no db write. Rows32 algorithm21 wrote all64 expected values twice;all observed pointers were256-byte aligned. Extra memset/synchronization timing limits remain. This agrees with the K=1 BGRAD issue fixed in NVIDIA CUDA12.3Update1;actual Candidate cuBLAS is12.2.5.6. Minimal candidatebbaaad5 uses exact upstream-gradient reshape for single-row db and retains unfolded dW GEMM,with a nonuniform-gradient regression.260458 requestsoneGPU for failedmatrix/newnativegrad/5guardnodes,then actualTrainer twoarms/196masks and conditioned-reference comparison. Candidate is not GPU-validated;noL2,42complete/66remaining. 260458.0(qh04,one RTX4090) endedFAILED1:0. The previously failed fullTorch gradient matrix and new native nonuniform-gradient regression passed;host guards4passed/1failed,zero skips. Single-row repair is verified within those two scopes. A warm nested replay returned allones onthefirstoutercall(15/16different,max2),before policy changed;Trainer didnotstart and196masks were notcaptured.448c771 expands ordinary inner operators only while an outer hostDAG is beingtraced,preserving input dependencies without globally disabling later replay.260481 requestsoneGPU for frozenoldcall pairing,failedguard andnewchangedinput test,then originalTrainer twoarms/196masks andconditioned comparison;the sixpassed source nodes are reused.42complete/66remaining;fulltrajectoryL2 andindependentclassificationL4 remainseparate. 260481.0(qh04,one RTX4090) endedFAILED1:0 at a newly added collector Torch-presence assertion;paired arms0,source tests0,andTrainer didnotstart.This is not a numerical failure.An explicit runtimeRoot can publish an independent Torch namespace even withSHIM=0;presence/owner alone cannot show that jt-native entrypoints were replaced.V2 preserves startup,checks actual jt.Module/nn.Module/GraphReplay identities,and records Torch origin/owner;strict oldfailure/newexact gates remain.260509 requestsoneGPU on unchanged448 source;sixpassed nodes are reused,42complete/66remaining. 260509.0 (qh04, one RTX4090) ended FAILED1:0: paired old/fixed nested dependencies and both nested tests passed with zero skips; six prior nodes are reused, giving eight targeted source nodes. Full Core/Smoke validation remains open. Each real Trainer arm captured393 gradients and all196 forward/recompute masks, matching the Native conditioning masks; only212 gradient records were byte-exact and181 differed, so full observer fidelity failed. 260558.0 (qh10, one RTX4090) COMPLETED0:0 means a valid diagnostic only: two baselines without the mask observer already differed in183/393 LoRA_B gradients despite identical forward/loss/inputs/RNG. Empty-profile and mask-retention arms were therefore not executed. Both baselines retained the common original forward hook, so these were not entirely unobserved executions. No new official L2/L4 credit;42 complete/66 remaining. Next260623.0 is running on qh04 with one RTX4090: reconstruct attention from original projections/RoPE/mask, compare the old forward boundary, then repeat complete backward eight times using fixed synthetic nonrandom dOut. Actual training dOut is unavailable; this is not training-backward reproduction. 260623.0 (qh04, one RTX4090) COMPLETED0:0: reconstruction from frozen projections, original RoPE and real mask exactly reproduced the259996.0 attention-forward SHA. Reconstructed-provenance and separately materialized inputs both actually used layout0; each produced byte-identical complete dQ/dK/dV across eight calls. All50 raw files/16588800 bytes were SHA-verified; RNG unchanged and fallback0. Fixed synthetic nonrandom dOut limits this to kernel repeatability for these inputs/layout/upstream gradient, not original training backward or full-model determinism. No deterministic option or production math changed. Loaded maps record the actual cuDNN library location; installed frontend1.32.1/cuDNN9.27.0.42. Next260639.0 (qh04, one RTX4090) checks three original LoRA parameter pairs and original2x54x1536 input: direct/checkpoint and dropout0/.05, eight repeats each, fixed synthetic upstream gradients, no mask observer or optimizer updates. Official totals remain42 complete/66 remaining. 260639.0 and260661.0 (both qh04, one RTX4090) COMPLETED0:0. Three original first-layer LoRA parameter pairs and2x54x1536 input were replayed with fixed synthetic upstream gradients, using tuple3 outputs and single concat output. All four direct/checkpoint x dropout0/.05 cases repeated eight times with byte-identical complete B gradients and zero A/input gradients; each set of96 files/2MiB was SHA-verified. Concat reused the same Candidate CUDA seed/offset, and its no-dropout gradients exactly matched the tuple reference. Neither protocol reproduced the full Trainer183-record instability. These are not original training backward or full observer-fidelity passes. Production math/dropout/tolerances unchanged; no official L2 credit. Retain classification failure with recovery condition: actual upstream dOut or preserved full-model dependencies; continue the ready Nemotron gap. 260806.0 (one RTX4090) ended COMPLETED0:0 and closes the independent Native L1/L3 side of tests/train/test_train_eval.py::test_train_eval_loop: original batch5,20 updates and checkpoints5/10/15/20 are retained; four real GSM8K evaluations each used10 samples, with scores0.1/0.2/0.3/0.4 and no swallowed EvalScope errors; JUnit1/1,zero skips. The minimal compatibility repair uses private PYTHONPATH EvalScope1.0.2/ANTLR4.9.3 only; Native Torch2.11.0+cu130,Transformers4.48.3 and original assertions are unchanged. The old252273 evaluation failure remains. Approximately4GiB checkpoint outputs were saved and SHA/CUDA optimizer storage metadata verified on node scratch; only458345 bytes of necessary evidence were retained. Native-side acceptance gives no Jittor/whole-node/L2/L4 credit; timing and sampled VRAM remain scheduling evidence only. Totals remain42 complete/66 remaining. The original L1/L3 sides of tests/train/test_train_eval.py::test_train_eval_loop are now accepted: Native260806.0 and Jittor260840.0 each used one actual RTX4090, ended COMPLETED0:0 and passed JUnit1/1 without skips. Original batch5,100 samples,20 updates,checkpoints5/10/15/20 and four10-sample GSM8K evaluations are unchanged. Jittor has676 parameters/one buffer on CUDA,20 actual microbatches with maximum encoded length366,zero final fallback,and finite logged loss/gradient norms with nonzero gradients. Jittor scores0.3/0.3/0.4/0.3 versus Native0.1/0.2/0.3/0.4 are independent uncontrolled trajectories,not L2 acceptance. Explicit L4 applicability/contract remains under review; cold elapsed time and sampled VRAM give no performance credit. The compatibility repair uses private EvalScope1.0.2/ANTLR4.9.3 only. Real Jittor optimizer files use portable pickle rather than Native ZIP; after validation on both real historical formats,the post-run archiver gained opcode-only metadata inspection without unpickling or changing the running original test/math. Old/new SHA and the amendment receipt are retained. Jittor created5.659GB checkpoint outputs on node scratch while preserving464849 bytes of evidence. Source feature branch support-unit-a-bf16-linear-vendor-20261213 is pushed/read back at4b2498c for review; Smoke,PR and source-main integration remain open. Totals remain42 complete/66 remaining.

ModernBERT264355.0,oneRTX4090 on qh06,passed cold compilation and real-writer preflight,then failed3:0 before original collection because the public Flash package lacks layers; Native263929 used SDPA. Archived cache retains scratchRPATH and is not proven portable. No new pass. [Failure/recovery](../support/evidence/a-modernbert-original-terminal-264355-20261215.en.md).

The Native Flash ABI prerequisite for Embedding0.6B is now verified: a private community Torch2.11/cu130 wheel passes full SHA/RECORD,85Python-file upstream identity,ELF and genuine isolated Native import without CUDA initialization. Full public SFT entry and exact asset routing also verify. Job267216 requests oneGPU but remains queued without an actual Step at this snapshot; the entire original and22checkpoints remain unexecuted. No official stage or43/65 count changes. See[prerequisite and execution boundaries](../support/evidence/a-embedding-native-flash-readiness-20261215.en.md).

Native embedding original267216.0 completes on qh04/one4090:437microsteps,110updates,22fully-read checkpoints and all392optimizer counters at each save; actualBF16Flash forward/backward, independent audit and transportSHA verify. Native-onlyL1/L3; Candidate original,L2/L4 remain open.326seconds and1.293GiB peakallocated are scheduling-only;43/65counts unchanged. See[Native original evidence](../support/evidence/a-embedding-native-original-267216-20261216.en.md).

Embedding Candidate268858.0/268911.0 failed preflight before original training; old privateC9 lacks sum_out required by realGQA backward. Recovery pins clean public cuda9896a644. Snapshot269015.0 runs on qh17/one4090 without pass credit;Native267216.0 is reused,43/65unchanged. See[failure and recovery evidence](../support/evidence/a-embedding-candidate-original-recovery-20261216.en.md).

Embedding original269015.0 now passes JittorL1/L3 on qh17/one4090:437microsteps,110updates,22full checkpoint readbacks,all392optimizer counters at every original save;392FP32 adapters change eachsave,realBF16Flash forward/backward,fallback0 and independent terminal/transportSHA audit pass. Native267216.0 is reused;L2/L4 remain open,43/65unchanged. Public cuda9896a644 is reused and oldfailures retained;coldtiming/allocatorpeaks are scheduling-only. See[original acceptance](../support/evidence/a-embedding-candidate-original-269015-20261216.en.md).

ModernBERT original 269473.0 passes Jittor L1/L3 on a single RTX 4090: 990 microsteps, 248 Trainer updates, five checkpoint readbacks and 20 CUDA inference samples. Native263929.0 is reused. L2/L4 remain open. [Evidence](../support/evidence/a-modernbert-original-269473-20261216.en.md).

<a id="unit-execution-utils"></a>

#### Utility computation

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py; tests/utils/test_torch_utils.py`.

Selected CPU/host: 8; CUDA L1/L2/L3/L4: 14/9/0/5. Original Jittor/native batches: [Jittor cpu-logic-candidate · 6/0/0](#execution-cpu-logic-candidate), [PyTorch cpu-logic-oracle · 6/0/0](#execution-cpu-logic-oracle), [Jittor ray-gkd-candidate-topk-cpu4 · 4/0/0](#execution-ray-gkd-candidate-topk-cpu4), [PyTorch ray-gkd-oracle-topk-cpu4 · 4/0/0](#execution-ray-gkd-oracle-topk-cpu4), [Jittor c-find-sub-module-no-build-failure · 0/0/0](#execution-c-find-sub-module-no-build-failure), [PyTorch c-find-sub-module-native-cpu · 1/0/0](#execution-c-find-sub-module-native-cpu), [Jittor c-find-sub-module-jittor-cpu · 1/0/0](#execution-c-find-sub-module-jittor-cpu); [Jittor multi-teacher-candidate · 3/0/0](#execution-multi-teacher-candidate), [Jittor multi-teacher-candidate-l2 · 3/0/0](#execution-multi-teacher-candidate-l2), [PyTorch multi-teacher-oracle · 3/0/0](#execution-multi-teacher-oracle), [PyTorch multi-teacher-oracle-l2 · 3/0/0](#execution-multi-teacher-oracle-l2), [Jittor teacher-advantage-candidate · 2/0/0](#execution-teacher-advantage-candidate), [PyTorch teacher-advantage-oracle · 2/0/0](#execution-teacher-advantage-oracle), [PyTorch teacher-advantage-oracle-l2 · 2/0/0](#execution-teacher-advantage-oracle-l2), [PyTorch c-topk4-torch-cuda-20261208 · 4/0/0](#execution-c-topk4-torch-cuda-20261208), [Jittor c-topk4-jittor-cuda-20261208 · 4/0/0](#execution-c-topk4-jittor-cuda-20261208), [PyTorch c-streaming4-native-nccl2-261025 · 4/0/0](#execution-c-streaming4-native-nccl2-261025), [Jittor c-streaming4-candidate-nccl2-262370 · 4/0/0](#execution-c-streaming4-candidate-nccl2-262370). Raw logs retained privately; source links alone are not execution evidence.

The four exact originals are `TestPacked::test_single_sample`, `TestPacked::test_two_samples`, `TestNonPacked::test_no_offset`, and `TestNonPacked::test_with_offsets` in `tests/utils/test_assemble_teacher_topk_logprobs.py` (fixed test source SHA-256 `d3bbc1696aef7a8eff5bf87f83c1b45cd778b55e29e3c26957874c9fc84664ba`). Each explicitly passes `torch.device('cpu')` and asserts synthetic top-k values, indices and padding for at most two samples and sequence length 9. All four official originals passed in native PyTorch and Jittor ([historical CPU step evidence](../support/evidence/c-topk4-cpu-reference-20261208.json)); the independent CPU comparison covers eight output tensors, 106 scalars and `-Inf` masks. Under the [testing rule](testing.en.md#cuda-acceptance-v2), performance L4 requires synchronized realistic-scale speed, peak memory and a stated threshold. **L4 is not applicable to each of these four originals**: none requests performance or makes a performance claim. This is no performance pass and adds no CUDA credit. Although each job was allocated one GPU, the actual original test device was CPU. Original report SHA-256: PyTorch `dff6cc735ea9880de6b06e3be0bb51c00ef93bf494c8ab02f2828c3bbbb7707c`, Jittor `24eb0f0c616cdc7c4e3aca983bc5f6a428354c7b9618d4267871613414efa1dc`; the per-node source and policy audit remains in the private archive.

<a id="c-host63-reaudit-20261213"></a>

C original-host63 review now records59 original nodes without a GPU stage and4 accepted real GPU conditional branches. This is not CPU-only API/library hardware support or exclusion by default CPU. Reuse Native261025.1; candidate262370.1 on2distinct4090GPUs passed4originals/40barriers per rank, with actual CUDAint32[1] markers summing to[1],zero fallback and exact NO_BUILD caches. Retain all63 historical CPU passes and failures; R7-R10 failures remain failures. Configuration is bounded by JT_MPI=0,Slurm allow-task-sharing,private cwd/project-root and original find_spec(vllm)=None. Home-wide scanning had pulled external jittor_vllm.egg-info into an optional-dependency guard; task-directory scoping fixes contamination without core changes. The Socket path disables P2P/IB/SHM; no default-SHM/default-installation/full-library claim. Move only4existing host IDs toCUDA: C59/39,unique remains214,L1 140→144,no addedL2/L3/L4,execution batches86→88,each4unique rather than8rank-local calls. Earlier pending snapshots are dated history; the four missingGPU stages are accepted. Downstream publication is verified by the main commit containing this evidence. See[63-node review](../support/evidence/c-host63-reaudit-20261213.en.md),[Chinese checklist](../support/evidence/c-host63-reaudit-20261213.checklist.zh.md) and[actualGPU evidence](../support/evidence/c-streaming4-nccl2-262370.en.md).

<a id="unit-execution-tuners"></a>

#### Adapter forward

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/tuners/test_swift_base.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 20/20/0/0. Original Jittor/native batches: [PyTorch c-swift-forward4-shared-init-torch-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-torch-cuda-20261208), [Jittor c-swift-forward4-shared-init-jittor-cuda-20261208 · 4/0/0](#execution-c-swift-forward4-shared-init-jittor-cuda-20261208). Raw logs retained privately; source links alone are not execution evidence.

<a id="unit-execution-cls_alignment"></a>

#### Classification training alignment

Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `tests/test_align/test_cls.py`.

Selected CPU/host: 0; CUDA L1/L2/L3/L4: 1/0/1/0. Original Jittor/native batches: [PyTorch b-cls-align-native-original-20261211 · 1/0/0](#execution-b-cls-align-native-original-20261211), [Jittor b-cls-align-jittor-original-20261211 · 1/0/0](#execution-b-cls-align-jittor-original-20261211). Raw logs retained privately; source links alone are not execution evidence.

Complete original L1 reuses254195.2/253452.0;255394.2 supplements only fourth-config saving and its two200-response inference calls. Four configurations total448updates and2,316 saved-state observations. Only original training/save/checkpoint-inference L3 passes. One late-unchanged BF16 bias is retained. No L2, resume, RNG restoration, Torch interoperability, default-install or full-node credit. For the first configuration, controlled cuDNN matched 290 first-batch forward observations and four losses. Accumulated gradients still differ. See [full evidence](../support/evidence/b-cls-alignment-original-l1-20261211.en.md). Step 294254.0 matched final-layer input normalization and Q, K and V projections exactly with gradients enabled and disabled. Full microbatch gradients remain unverified. Step 294478.0 matched 29 observations exactly and all 337 first-microbatch gradients within tolerance against the cuDNN attention controls. The default native path still differs. Step 294627.0 matched all four losses against the cuDNN control through the first update. Four accumulated gradient values exceeded tolerance and 320 zero locations differed.

<a id="unit-execution-c-host11"></a>

#### C group host utility originals (11 nodes)

At upstream Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), these unchanged originals passed independently under native PyTorch (Step `230314.0`, 11/0/0, JUnit SHA-256 `16a5113c0fbe782e001efff113b6c588ac7ffdd3c7a44958dbbbc1ff6fa37b72`) and Jittor (Step `230364.0`, 11/0/0, official JSON SHA-256 `d7dac20112666bf16bd51dbcd93da0793fe53f8fa703d8390cbf6ccd31d50112`). Every Jittor setup, call, and teardown passed. The recorded test device was CPU; parent-process fallback was 0→0. Each Slurm step allocated one GPU, but this is CPU/host evidence only and adds no CUDA L1–L4 credit. Numerical L2, training/resume L3, and realistic CUDA performance L4 are outside these original host assertions. Raw logs remain outside this repository.

- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_async_orm_base_class`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_async_reward_is_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_run_async_function_in_daemon_loop`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardFunctions::test_start_and_shutdown_event_loop_in_daemon`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardPerformance::test_async_reward_function_batch_performance`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_async_rewards.py::TestAsyncRewardPerformance::test_parallel_async_execution`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_async_rewards.py)
- [`tests/utils/test_file_utils.py::TestFileUtils::test_copy_files`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_file_utils.py)
- [`tests/utils/test_hub_utils.py::TestHubUtils::test_download_file_closes_response`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py)
- [`tests/utils/test_hub_utils.py::TestHubUtils::test_download_ms_file_preserves_bytes_and_closes_response`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_hub_utils.py)
- [`tests/utils/test_io_utils.py::TestIOUtils::test_jsonl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py)
- [`tests/utils/test_io_utils.py::TestIOUtils::test_jsonl2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_io_utils.py)

<a id="unit-execution-c-rewards24"></a>

#### C group rewards utility originals (24 nodes)

At fixed upstream Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), the unchanged originals below passed independently in native PyTorch (Step `229924.0`, 24/0/0, JUnit SHA-256 `e7653d4786c27df345b9177600cfa87406da95755411399bbb2bade0b7a5c182`) and Jittor (Step `229939.0`, 24/0/0, official JSON SHA-256 `bf79157b6dc8bdbafd034966d297b6b2f0833646e2cd2fb8b4bc0234e85407e6`). Every Jittor setup, call, and teardown passed. The test device was CPU and parent-process fallback was 0→0. Both Slurm steps allocated one GPU, but the original assertions are host-only and add no CUDA L1–L4 credit. Numerical CUDA L2, training/resume L3, and realistic CUDA performance L4 are outside this original scope. Raw logs remain outside this repository.

- [`tests/utils/test_rewards.py::TestMathAccuracy::test_pure_latex_format`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_in_long_text`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_multiple_steps_with_boxed`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_wrong_answer_no_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_batch_processing_no_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_plain_number`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_latex`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_long_text_with_answer_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_complex_expression`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_solution_with_answer_tag`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_wrong_answer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_mixed_batch_with_and_without_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_empty_solution`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_malformed_latex`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_answer_tag_with_extra_whitespace`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_multiple_answer_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_real_world_example_from_user`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_equivalent_fractions`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_different_forms_same_answer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_inline_math_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_latex_display_math_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathAccuracy::test_mixed_latex_delimiters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathORM::test_different_values_are_rejected_when_parsing_fails`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)
- [`tests/utils/test_rewards.py::TestMathORM::test_identical_cleaned_values_are_accepted_when_parsing_fails`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_rewards.py)

<a id="unit-execution-c-teacher24"></a>

#### C group multi-teacher host originals (24 nodes)

At fixed upstream Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), native PyTorch Step `230249.0` passed 24/24 unchanged originals (JUnit SHA-256 `c2385beaaeaae3e1c0daaafe3fa5fd34a29429605ea6afe4c08cdb9e2b2f343a`). Jittor Step `230253.0` at core `507742d6` passed 20/24 and failed four streaming calls (official JSON SHA-256 `764c9b6318976a42530ecb5c3c79f83135ca29abc610304f4de8e9db081d8660`). The four unchanged streaming originals passed at fixed core `94c30181` in Step `230401.0` (4/0/0; official JSON SHA-256 `b5a21c3fe12b5471d15f05719e6d5d5a39d9f4c47a7cebfa47f4c65ecc09d723`). The earlier four failures remain recorded; this is a source-bounded result, not a claim about another default core. All selected passing runs had CPU test placement, 0→0 parent fallback, and passing setup/call/teardown. GPU allocation to Slurm steps does not confer CUDA credit; numerical CUDA L2, training/resume L3, and realistic CUDA performance L4 are outside these host originals.

- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_empty_json_list`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_invalid_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_missing_url`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_multi_empty_tags_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_multi_json`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_non_dict_entry_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_none`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_overlapping_tags_rejected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_single_url`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestParseTeacherModelServer::test_parse_tags_coerced_to_str`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_get_tag_no_tag_returns_none`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_get_tag_reads_tag_key`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_one_to_one`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_single_teacher_all_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestRouteSamplesToTeachers::test_route_unmatched_fails_fast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_empty_subset_teacher_still_visited`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_multi_teacher_scatter_back`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_phase_split_concurrent_scatter`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_phase_split_non_main_no_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestFetchTeacherParsedByRouting::test_single_teacher_one_fetch`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

<a id="unit-execution-c-split1"></a>

#### C group string split host original (1 node)

The unchanged [`tests/utils/test_split_str_parts_by.py::test_split_str_parts_by`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_split_str_parts_by.py) passed under native PyTorch Step `229835.0` (JUnit SHA-256 `6fb97d7984e364a458f93aef91b80e8b05c6a0126cdf5eb72ed15b181944b5f7`) and Jittor CPU Step `229915.0` (official JSON SHA-256 `b9b17d28d6c422da356304589a24579c8fabbb94984d164b0623a7008782f473`), including Jittor setup/call/teardown. This is host evidence and adds no CUDA L1–L4 credit.

<a id="unit-execution-c-tuner-host5"></a>

#### C group PEFT and adapter host originals (5 nodes)

At fixed upstream Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), each unchanged original below passed in an independent native PyTorch JUnit and a Jittor official run, with all Jittor setup/call/teardown phases passed. Candidate test device was CPU and parent-process fallback was 0→0. Jittor Step `230417.0` failed as a batch because `test_save_to_peft_mix` failed, while `test_save_to_peft_param` passed; the former passed separately at fixed core `2656f495` in Step `230544.0`. This old failure remains part of the record. These source-bounded host outcomes add no CUDA L1–L4 credit. The original save/reload assertions are bounded state checks, not an optimizer trajectory or resume result. Raw logs remain private.

| Unchanged original node | Native Step / JUnit SHA-256 | Jittor Step / official JSON SHA-256 |
|---|---|---|
| [`tests/tuners/test_peft.py::TestPeft::test_lora_reload_by_peft`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | `230770.0` / `f047f8c3bc0ce3f3adea204131a7574331687b8464b312679e7fdc37af9737f5` | `232176.0` / `ba042cc572e58671aa5eb458b390f0582d4bb8d18ea608f68c7e891b9a64fae3` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_mix`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230408.0` / `20f3f91c00505b8d6dcc2d88557112950de2da0db931d0335407c856db6457d3` | `230544.0` / `7d5a028e2566ba7b56432f95eb68032dba986b1e948d66384342d5f9c3c26bba` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_ok`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230601.0` / `f87f54dc42b217ff38ffe9aa884ac5477217d772091142f76ecac325d43ce450` | `230632.0` / `67e4ef3198fa2dc74d922a49de7675590352e9d53205f9b489d4aa2972abad63` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_save_to_peft_param`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230408.0` / `20f3f91c00505b8d6dcc2d88557112950de2da0db931d0335407c856db6457d3` | `230417.0` / `6bb0203163bd50044e6883477b187184fa4afe736ab3a067726ef703dbd565c5` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_multiple_adapters`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `230640.0` / `11166ec21190315714213e6ce38651bedc3ab914c330e63715968151755ffd62` | `232139.0` / `6d500872946b33a20ea29b0c478d0e3bef8bfa8b7594b73023a971009265d195` |

<a id="unit-execution-c-tuner-host3-20261205"></a>

#### C group PEFT and adapter originals, CPU scope (3 additional nodes)

For pinned Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), each unchanged official original below collected exactly one node in native PyTorch CPU and Jittor official JSON reports; setup, call and teardown passed on both sides. Each numeric Jittor Slurm Step finished `COMPLETED 0:0`. Although each Jittor job was allocated one RTX 4090, all enumerated named parameters at model load and before and after Swift.prepare_model reported logical `cpu`. GPU allocation and a parent-process CUDA probe do not establish test-tensor CUDA residency. These are CPU-scope original-assertion results and add no CUDA L1–L4 credit. Raw logs and asset verification remain in the private evidence archive.

| Unchanged original node | Native PyTorch CPU official JSON SHA-256 | Jittor Step / official JSON SHA-256 |
|---|---|---|
| [`tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_modules_to_save`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | `4a165b964787125f5ffb4eba71f3ac29cdb5433f189e66307f4e878924f34756` | `239567.1` / `fba5ea5ed380cececb245ac672e848459ee33100859fe4b83a3cb109056411c8` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `f1091de68b4e8e44ee6683e6756944c0ca1bf9c68b41b9ed19ec0a921f5d8593` | `239578.1` / `05c4bbac42889258c286045ac8837fa467682ad5b06f02907ee2b95933421447` |
| [`tests/tuners/test_swift_base.py::TestSwift::test_swift_adapter_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py) | `693e365f441ac3fceaa00b5275648acdf7f1eab748b1a5ab9f6d8a6f98cb4933` | `239587.1` / `3dd243a7261e70c3565fa934fe29780b9baf0dd6ea004ceb1ac497c17fbeeac0` |


Level boundary: the `test_swift_modules_to_save` original also checks `lora2` selection and classifier state after saving, changing it to constant 2.0 and reloading. The other two check baseline, deactivated and active logits relationships within each backend. Both original assertions passed, but matching independent cross-framework raw weights or logits with the same input and seed were not retained, so this record does not claim general numerical L2 parity. None has an optimizer trajectory; the first original's save/reload state assertion passed, while training-trajectory L3 is inapplicable, and L3 is inapplicable to the other two. There is no realistic performance size, threshold or claim, so L4 is inapplicable. These boundaries do not change the CPU-scope result or CUDA count above.

<a id="unit-execution-c-bounded-peft-state-20261205"></a>

#### C group PEFT and state dict original assertions with device evidence pending (2 nodes)

For these unchanged official cases at Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2), native PyTorch CPU and Jittor each collected exactly one node and passed setup/call/teardown; the numeric Jittor Steps ended `COMPLETED 0:0`. Each Jittor job allocated one RTX 4090, but the reports establish only a parent process CUDA probe and zero fallback. They do not establish placement of model weights, adapter parameters or compared tensors in the test worker. This records original assertion passes only: **neither node is added to the 99 selected CPU/host nodes or 51 selected CUDA L1 nodes**, and no cross framework L2, training L3 or performance L4 pass is claimed. Raw JSON/JUnit, the placement correction and earlier failures remain in the external evidence.

| Unchanged official node | Native PyTorch CPU original artifact | Jittor numeric Step / official JSON SHA-256 | Device evidence gap |
|---|---|---|---|
| [`tests/tuners/test_peft.py::TestPeft::test_peft_lora_dtype`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py) | Step `230804.0`, original JUnit SHA-256 `a95f01563cf34364f1fcffeecb92f10f70e213e6db1f5072c31a4831e11caac0` | `237936.0` / `8c29b7d78def8d797a6906e4c3b4317211ae669350f111092c5cf52feee8d905` | No direct test worker parameter or tensor placement trace |
| [`tests/tuners/test_extra_state_dict.py::TestExtraStateDict::test_swift_extra_state_dict`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_extra_state_dict.py) | Official JSON SHA-256 `1cbf6231047330683d7d637434e156f5a982ed00056846a6645371596252ba84`, actual 0 GPUs | `238180.0` / `8c29f08127e8f566fad26c5f8dc4f7b0f7b34c99089d032b2d6ead87b9934312` | The frozen StructBERT trace samples only the first model parameter as logical `cpu`, not all parameters or intermediate tensors |

<a id="unit-execution-c-skips5"></a>

#### C group official source skips (5 nodes)

The fixed upstream Swift [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) decorates these five collected originals with `@unittest.skip`. Their bodies are not run under official pytest semantics. They remain source-backed skips, not passes; they add no CPU or CUDA L1–L4 credit. The source SHA-256 values below were checked against the frozen upstream snapshot. No decorator was removed and the skipped bodies were not run separately.

- [`tests/tuners/test_peft.py::TestPeft::test_lora_merge`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_peft.py): `@unittest.skip`; source SHA-256 `6a0d15056e354842027cdf617f125eced7772b645416d2032dec3f987e0d75f4`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_on_diffusers_v1`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_on_diffusers_v2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_scetuning.py::TestSCETuning::test_scetuning_part_mixin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_scetuning.py): `@unittest.skip('Legacy test cases')`; source SHA-256 `e98c3cbda24aee9a63b1250b3baa727f596aae518e7e7a550d1aac3a7e75be0a`.
- [`tests/tuners/test_swift_restuning.py::TestSwiftResTuning::test_swift_restuning_diffusers_sd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_restuning.py): `@unittest.skip('swift3.0')`; source SHA-256 `090fca2eece10f4902ac0e709db258722ef5fee90a5ed5e4bcc5f16f64b17f47`.

<a id="representative-history"></a>

### Historical CPU and Ascend coverage

The [reviewed index](../support/representative-history.json) lists representative runs from revision 629. They used earlier framework builds and include reduced inputs, functional checks and staged runs. The current release totals are unchanged. Raw execution receipts remain private.

| Scope | CPU | Ascend | Counting rule |
|---|---:|---:|---|
| Accepted official test nodes | 295 | 117 | 89 in common, 323 distinct node IDs |
| Paired example workflows | 9 | 28 | 37 backend pairs, counted separately from unit tests |

Another 4 Ascend checks did not pass. Native-only attempts are excluded. The task sections below identify the selected scripts and limits. A workflow result alone does not establish full-directory coverage, numerical agreement, training quality or performance.

<a id="examples-train-tuners-lora"></a>

## LoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

<a id="history-examples-train-tuners-lora"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/tuners/lora/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | LoRA training, optimizer step and checkpoint readback. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32, Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 2 configs | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora)<br>[Separate adapted batch: lora-tiny-save-reload](#adaptation-execution-lora-tiny-save-reload)<br>[Separate adapted batch: lora-qwen-neftune](#adaptation-execution-lora-qwen-neftune) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `lora-tiny-save-reload` | synthetic tiny Llama, Save and reload in an independent process; input details pending, FP32, Swift ff512877; exact tested Jittor/compat versions pending | Independent native PyTorch; 183 cross-backend arrays, maximum difference 9.54e-7; original tolerance pending | Bounded L1/L2/L3 record; performance unverified; Does not cover the complete official task, current default pins, other models or precisions; original command pending |
| `lora-qwen-neftune` | Qwen2-0.5B, Three LoRA + NEFTune steps with matched noise, FP32, Swift ff512877; other tested versions pending | Independent same-noise comparison; 5727 checks without failure, 336 updated tensors; threshold pending | Bounded L1/L2/L3 record; performance unverified; Other noise, reload, models, precisions and multi-GPU untested; current default pins not implied |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `lora-tiny-save-reload` | Public LoRA save/reload test; original node ID and complete CLI pending | 13 checks passed for this selected configuration; [batch summary](#adaptation-execution-lora-tiny-save-reload) |
| `lora-qwen-neftune` | Original runner, node ID and complete CLI pending | Selected three-step configuration passed; no full formal-task acceptance; [batch summary](#adaptation-execution-lora-qwen-neftune) |

<a id="adaptation-execution-lora-tiny-save-reload"></a>

### Selected adapted batch: lora-tiny-save-reload

Actual selected result: 13 checks passed for this selected configuration. Bounded L1/L2/L3 record; performance unverified.

Configuration: synthetic tiny Llama; Save and reload in an independent process; input details pending; FP32; Swift ff512877; exact tested Jittor/compat versions pending.

Reference and tolerance: Independent native PyTorch; 183 cross-backend arrays, maximum difference 9.54e-7; original tolerance pending.

Actual tool / command boundary: Public LoRA save/reload test; original node ID and complete CLI pending.

Limit: Does not cover the complete official task, current default pins, other models or precisions; original command pending.

[Fixed earlier public task record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-lora-qwen-neftune"></a>

### Selected adapted batch: lora-qwen-neftune

Actual selected result: Selected three-step configuration passed; no full formal-task acceptance. Bounded L1/L2/L3 record; performance unverified.

Configuration: Qwen2-0.5B; Three LoRA + NEFTune steps with matched noise; FP32; Swift ff512877; other tested versions pending.

Reference and tolerance: Independent same-noise comparison; 5727 checks without failure, 336 updated tensors; threshold pending.

Actual tool / command boundary: Original runner, node ID and complete CLI pending.

Limit: Other noise, reload, models, precisions and multi-GPU untested; current default pins not implied.

[Fixed earlier public task record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-full"></a>

## Full-parameter fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

<a id="history-examples-train-full"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/full/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | Full-parameter fine-tuning in stages. The complete optimizer was not reloaded in this workflow. |

### Device validation


<a id="cuda-4090-examples-train-full"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/full/qwen2_5_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/qwen2_5_32b.sh) | Insufficient hardware | Qwen2.5-32B BF16 full training with ZeRO-3 and no offload. The two FP32 Adam moments alone need about 238 GiB, above the total memory of eight cards. |
| [`examples/train/full/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/train.sh) | Original GPU layout needs adjustment | For Qwen2.5-7B-Instruct full BF16 training, weights plus BF16 gradients alone exceed 24 GiB on the original single GPU. Preflight a sharded configuration. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | synthetic tiny Llama FP32; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full) |

<a id="examples-train-qlora"></a>

## Quantized LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

<a id="history-examples-train-qlora"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/qlora/bnb/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora/bnb/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | Four-bit NF4, rank-8 LoRA, two updates, save and readback. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B NF4; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B NF4; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-qlora) |

<a id="examples-train-grpo"></a>

## GRPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

<a id="history-examples-train-grpo"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/grpo/internal/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/transformers.sh) | `Qwen/Qwen2.5-7B` | Both GRPO steps used zero learning rate. A nonzero parameter update remains unverified. |

### Device validation


<a id="cuda-4090-examples-train-grpo"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/grpo/external/grpo_32b_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_32b_full.sh) | Insufficient hardware | Qwen2.5-32B BF16 full training with ZeRO-3 and no offload. The two FP32 Adam moments alone need about 238 GiB, above the total memory of eight cards. |
| [`examples/train/grpo/external/grpo_7b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/grpo_7b.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/grpo/external/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_full.sh) | Original GPU layout needs adjustment | The unquantized BF16 Qwen3-30B-A3B rollout weights need about 56 GiB. The supplied separate rollout uses one GPU. Reassign training and rollout cards together. |
| [`examples/train/grpo/external/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/external/moe_lora.sh) | Original GPU layout needs adjustment | The unquantized BF16 Qwen3-30B-A3B rollout weights need about 56 GiB. The supplied separate rollout uses one GPU. Reassign training and rollout cards together. |
| [`examples/train/grpo/internal/moe_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_full.sh) | Original GPU layout needs adjustment | The unquantized BF16 Qwen3-30B-A3B rollout weights need about 56 GiB. The colocated rollout uses TP=2, about 28 GiB per GPU for weights alone. Increase TP and recheck the engine budget. |
| [`examples/train/grpo/internal/moe_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/moe_lora.sh) | Original GPU layout needs adjustment | The unquantized BF16 Qwen3-30B-A3B rollout weights need about 56 GiB. The colocated rollout uses TP=2, about 28 GiB per GPU for weights alone. Increase TP and recheck the engine budget. |
| [`examples/train/grpo/internal/vllm_72b_4gpu.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_72b_4gpu.sh) | Original GPU layout needs adjustment | The original vLLM TP=4 divides about 134 GiB of BF16 weights across four GPUs, exceeding 24 GiB per GPU. The original engine budget is 55% of device memory. Increase TP and reassess the budget. |
| [`examples/train/grpo/internal/vllm_lora_qwenvl72b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/vllm_lora_qwenvl72b.sh) | Original GPU layout needs adjustment | The original vLLM TP=4 divides about 134 GiB of BF16 weights across four GPUs, exceeding 24 GiB per GPU. The original engine budget is 50% of device memory. Increase TP and reassess the budget. |
| [`examples/train/grpo/multi_node/Qwen2_5_32B_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/Qwen2_5_32B_full.sh) | Insufficient hardware | Qwen2.5-32B BF16 full training with ZeRO-3 and no offload. The two FP32 Adam moments alone need about 238 GiB, above the total memory of eight cards. |
| [`examples/train/grpo/multi_node/colocate_multi_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node1.sh) | Insufficient hardware | Qwen2.5-Math-7B BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/grpo/multi_node/colocate_multi_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/colocate_multi_node2.sh) | Insufficient hardware | Qwen2.5-Math-7B BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/grpo/multi_node/server_multi_node.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/server_multi_node.sh) | Multi-node allocation pending | The original layout uses 16 GPUs across two rollout and two training nodes. Confirm whether both roles can be redistributed within eight GPUs while retaining cross-node communication. |
| [`examples/train/grpo/multi_node/train_dlc.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/multi_node/train_dlc.sh) | Multi-node allocation pending | The original multi-node layout uses eight GPUs per node. Confirm a joint DLC allocation with fewer GPUs per node that still supports rollout TP=4. |
| [`examples/train/on_policy_distillation.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/on_policy_distillation.sh) | Insufficient hardware | Qwen3-8B-Base BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 26.1 GiB per GPU, before gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-grpo) |

<a id="examples-train-rlhf-dpo"></a>

## DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

<a id="history-examples-train-rlhf-dpo"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/rlhf/dpo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo/lora.sh) | `Qwen/Qwen2.5-7B-Instruct` | DPO training and saving. Cross-backend error was not measured. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-dpo) |

<a id="examples-train-rlhf-rm"></a>

## Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

<a id="history-examples-train-rlhf-rm"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/rlhf/rm/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm/train.sh) | `Qwen/Qwen2.5-7B-Instruct` | Reward-model training, evaluation, saving and readback. Score equality was not checked. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-rm) |

<a id="examples-train-rlhf-ppo"></a>

## PPO reinforcement learning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

<a id="history-examples-train-rlhf-ppo"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/rlhf/ppo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/lora.sh) | `PPO LoRA` | PPO training and readback were checked separately. The native parent run remains failed. |

### Device validation


<a id="cuda-4090-examples-train-rlhf-ppo"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/rlhf/ppo/full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/full.sh) | Insufficient hardware | Swift learns both an 8B policy and an 8B value model initialized from the reward checkpoint. Their weights, gradients, FP32 master weights and Adam moments alone conservatively total about 238 GiB, before the frozen reference and reward models. |
| [`examples/train/rlhf/ppo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo/lora.sh) | Insufficient hardware | Policy and value each use an approximately 8B BF16 base. With ZeRO-2 they replicate together at around 30 GiB per rank before the frozen reward model. Use weight sharding or a validated shared-base design. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-ppo) |

<a id="examples-train-rlhf-gkd"></a>

## GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

<a id="history-examples-train-rlhf-gkd"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/rlhf/gkd/full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd/full.sh) | `Qwen/Qwen2.5-7B` | GKD training and validation completed. A reload check failed before a separate readback passed. No uninterrupted run passed. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd)<br>[Separate adapted batch: gkd-qwen-two-modes](#adaptation-execution-gkd-qwen-two-modes) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-gkd); batch detail pending | Historical reuse needs recheck against this repository. |


| Selected CUDA run |
|---|
| [One update each for full-vocabulary and top-k distillation](cuda-evidence/public-swift-gkd-188171-121.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `gkd-qwen-two-modes` | Qwen2-0.5B, Four offline text rows, batch 1, length 128, generation cap 32; full-vocab and top-k16 each one step, FP32, Swift ff512877; tested core/compat versions pending | Distinct teacher model; finite nonzero loss/gradient/update, frozen base and independent CUDA reload; numerical tolerance pending | Bounded adapted L1/L3; L2/L4 unverified; Original upstream GKD node not directly run; vLLM, remote data and whole formal task unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `gkd-qwen-two-modes` | tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda; full original CLI pending | Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-gkd-qwen-two-modes) |

<a id="adaptation-execution-gkd-qwen-two-modes"></a>

### Selected adapted batch: gkd-qwen-two-modes

Actual selected result: Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1/L3; L2/L4 unverified.

Configuration: Qwen2-0.5B; Four offline text rows, batch 1, length 128, generation cap 32; full-vocab and top-k16 each one step; FP32; Swift ff512877; tested core/compat versions pending.

Reference and tolerance: Distinct teacher model; finite nonzero loss/gradient/update, frozen base and independent CUDA reload; numerical tolerance pending.

Actual tool / command boundary: tools/test_public_swift_gkd_cuda.py::test_public_swift_gkd_full_vocab_and_topk_cuda; full original CLI pending.

Limit: Original upstream GKD node not directly run; vLLM, remote data and whole formal task unverified.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/6785e93feeb7502341719a6b116c7e8493091495). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer"></a>

## Language-model inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

<a id="history-examples-infer"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/infer/cli_demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/cli_demo.sh) | `Qwen/Qwen2.5-1.5B-Instruct` | CLI inference with matching prompt IDs, generated IDs and response text. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | TinyLlama; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer)<br>[Separate adapted batch: infer-local-dataset-stream](#adaptation-execution-infer-local-dataset-stream) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer); batch detail pending | Historical reuse needs recheck against this repository. |


| Selected CUDA run |
|---|
| [Two-row streamed dataset inference](cuda-evidence/public-swift-infer-dataset-188171-148.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `infer-local-dataset-stream` | Qwen2.5-1.5B, Two local dataset rows, stream=true; Arrow user message has role/content/loss/loss_scale, FP32, Swift ff512877; tested Jittor/compat versions pending | No independent native numerical oracle; CLI and CUDA execution assertions only | Bounded adapted L1; L2/L3/L4 unverified; Original remote Qwen2-7B/Alpaca node, other engines and answer quality untested |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `infer-local-dataset-stream` | tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda; observed swift infer --val_dataset --stream true flags; full parameters and paths pending | Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-infer-local-dataset-stream) |

<a id="adaptation-execution-infer-local-dataset-stream"></a>

### Selected adapted batch: infer-local-dataset-stream

Actual selected result: Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1; L2/L3/L4 unverified.

Configuration: Qwen2.5-1.5B; Two local dataset rows, stream=true; Arrow user message has role/content/loss/loss_scale; FP32; Swift ff512877; tested Jittor/compat versions pending.

Reference and tolerance: No independent native numerical oracle; CLI and CUDA execution assertions only.

Actual tool / command boundary: tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda; observed swift infer --val_dataset --stream true flags; full parameters and paths pending.

Limit: Original remote Qwen2-7B/Alpaca node, other engines and answer quality untested.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/469ca552d839f140a2fb8854defcf4f897915b8d). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-vllm"></a>

## vLLM inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)


<a id="cuda-4090-examples-infer-vllm"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/infer/vllm/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mtp.sh) | Original GPU layout needs adjustment | The original vLLM TP=4 divides about 149 GiB of BF16 weights across four GPUs, exceeding 24 GiB per GPU. The original engine budget is 90% of device memory. Increase TP and reassess the budget. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-3B TP=2, Qwen2.5-7B DP=2 × TP=2, Qwen2.5-Omni-7B DP=2 | Partially verified | [CUDA evidence](cuda-evidence/official-vllm-cuda.md) | Four matched requests per script. Full dataset and MTP remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/vllm/mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_tp.sh) | [Bounded result](cuda-evidence/official-vllm-cuda.md) |
| [`examples/infer/vllm/dp_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/dp_tp.sh) | [Bounded result](cuda-evidence/official-vllm-cuda.md) |
| [`examples/infer/vllm/mllm_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm/mllm_ddp.sh) | [Bounded result](cuda-evidence/official-vllm-cuda.md) |
<a id="examples-deploy"></a>

## Model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy)<br>[Separate adapted batch: deploy-infer-batch](#adaptation-execution-deploy-infer-batch) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


| Selected CUDA run |
|---|
| [Public Transformers batch endpoint with two completions](cuda-evidence/public-swift-infer-batch-188171-82.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `deploy-infer-batch` | Qwen2.5-1.5B, Two independent HTTP POST /infer/ requests, eight completion tokens each; stream=true returned expected HTTP 400, FP32, Swift ff512877; tested core/compat versions pending | Two nonempty responses with distinct IDs; no independent native numerical oracle | Bounded adapted L1; L2/L3/L4 unverified; Outer swift dispatcher, streaming generation, server concurrency, other engines and answer quality untested; earlier failure preserved |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `deploy-infer-batch` | test_public_swift_deploy_infer_batch_endpoint_cuda; direct official swift/cli/deploy.py to deploy_main; complete original CLI pending | Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-deploy-infer-batch) |

<a id="adaptation-execution-deploy-infer-batch"></a>

### Selected adapted batch: deploy-infer-batch

Actual selected result: Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1; L2/L3/L4 unverified.

Configuration: Qwen2.5-1.5B; Two independent HTTP POST /infer/ requests, eight completion tokens each; stream=true returned expected HTTP 400; FP32; Swift ff512877; tested core/compat versions pending.

Reference and tolerance: Two nonempty responses with distinct IDs; no independent native numerical oracle.

Actual tool / command boundary: test_public_swift_deploy_infer_batch_endpoint_cuda; direct official swift/cli/deploy.py to deploy_main; complete original CLI pending.

Limit: Outer swift dispatcher, streaming generation, server concurrency, other engines and answer quality untested; earlier failure preserved.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/6c3b44b6729c90f0e49b050bae3a1b8f74f10524). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-export-merge-lora-sh"></a>

## LoRA weight merging

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

<a id="history-examples-export-merge-lora-sh"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/export/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) | `Qwen/Qwen2.5-7B-Instruct` | Each backend merged and reloaded its own LoRA adapter. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Qwen2-0.5B SimPO adapter; original merge export, fresh-process reload and one FP32 inference input | Bounded CPU case passed | [Bounded CPU merge evidence](cuda-evidence/merge-lora-simpo-cpu.md) | Program GPUs: 0, although the allocation included one. This does not update the separate historical CUDA configuration; the earlier pre-export CUDA failure remains. |
| NVIDIA / CUDA | Fixed merge_lora.sh; local Qwen2-0.5B SimPO checkpoint-4, FP32 eager, actual CUDA export and fresh reload | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh)<br>[Separate adapted batch: merge-lora-simpo-cuda](#adaptation-execution-merge-lora-simpo-cuda) | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-export-merge-lora-sh); batch detail pending | Historical reuse needs recheck against this repository. |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/export/merge_lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh) | [Bounded result](cuda-evidence/merge-lora-simpo-cuda.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `merge-lora-simpo-cpu` | Qwen2-0.5B with a four-step SimPO LoRA checkpoint, Original merge_lora.sh export with checkpoint placeholder resolved; one two-token reload input, FP32 CPU; program GPUs zero, Fixed official Swift ff512877; selected local checkpoint and task-local CPU runtime | Adapter versus merged fresh-process logits: maximum absolute error 2.10e-5 <= 3e-4, maximum relative error 1.86e-5 <= 1e-3; top-one equal | Selected CPU merge and reload passed; no CUDA or performance result claimed; An earlier CUDA attempt failed before export; the historical CUDA configuration uses different source and adapter |
| `merge-lora-simpo-cuda` | Qwen2-0.5B with a four-step SimPO LoRA checkpoint, Original merge_lora.sh export with checkpoint placeholder resolved; one two-token fresh-reload input, FP32 eager, one NVIDIA CUDA GPU used by the program, Fixed official Swift ff512877; Jittor and compatibility core 507742d in an isolated task runtime | Adapter versus merged CUDA logits: maximum absolute error 2.22e-5 <= 3e-4, maximum relative error 2.11e-5 <= 1e-3; top-one equal | Selected fixed-link CUDA merge case passed; training state not applicable and performance not measured; Only the selected local checkpoint and input were checked. Prior cache-guard failures and separate CPU and historical CUDA records remain |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `merge-lora-simpo-cpu` | Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process merged-model inference | Export, reload and enclosing program exited zero; merged artifact persisted and remained usable; [batch summary](#adaptation-execution-merge-lora-simpo-cpu) |
| `merge-lora-simpo-cuda` | Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process CUDA reload and inference | Export, CUDA reload and enclosing program exited zero; merged artifact persisted, CUDA tensors and parameters were observed, fallback stayed zero; [batch summary](#adaptation-execution-merge-lora-simpo-cuda) |

<a id="adaptation-execution-merge-lora-simpo-cpu"></a>

### Selected adapted batch: merge-lora-simpo-cpu

Actual selected result: Export, reload and enclosing program exited zero; merged artifact persisted and remained usable. Selected CPU merge and reload passed; no CUDA or performance result claimed.

Configuration: Qwen2-0.5B with a four-step SimPO LoRA checkpoint; Original merge_lora.sh export with checkpoint placeholder resolved; one two-token reload input; FP32 CPU; program GPUs zero; Fixed official Swift ff512877; selected local checkpoint and task-local CPU runtime.

Reference and tolerance: Adapter versus merged fresh-process logits: maximum absolute error 2.10e-5 <= 3e-4, maximum relative error 1.86e-5 <= 1e-3; top-one equal.

Actual tool / command boundary: Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process merged-model inference.

Limit: An earlier CUDA attempt failed before export; the historical CUDA configuration uses different source and adapter.

[Bounded local evidence](cuda-evidence/merge-lora-simpo-cpu.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-merge-lora-simpo-cuda"></a>

### Selected adapted batch: merge-lora-simpo-cuda

Actual selected result: Export, CUDA reload and enclosing program exited zero; merged artifact persisted, CUDA tensors and parameters were observed, fallback stayed zero. Selected fixed-link CUDA merge case passed; training state not applicable and performance not measured.

Configuration: Qwen2-0.5B with a four-step SimPO LoRA checkpoint; Original merge_lora.sh export with checkpoint placeholder resolved; one two-token fresh-reload input; FP32 eager, one NVIDIA CUDA GPU used by the program; Fixed official Swift ff512877; Jittor and compatibility core 507742d in an isolated task runtime.

Reference and tolerance: Adapter versus merged CUDA logits: maximum absolute error 2.22e-5 <= 3e-4, maximum relative error 2.11e-5 <= 1e-3; top-one equal.

Actual tool / command boundary: Public swift export --adapters $ADAPTER_DIR --merge_lora true, then fresh-process CUDA reload and inference.

Limit: Only the selected local checkpoint and input were checked. Prior cache-guard failures and separate CPU and historical CUDA records remain.

[Bounded local evidence](cuda-evidence/merge-lora-simpo-cuda.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-eval-llm"></a>

## Language-model evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Fixed ff512877 vllm.sh and sglang.sh; Qwen2.5-1.5B-Instruct BF16, OpenCompass GSM8K 100; tested adapted Swift runtime and isolated SGLang 0.5.9 patch | Verified · 2 configurations | [Fixed-script CUDA evidence](cuda-evidence/eval-llm-gsm8k100-local.md) | Both linked scripts completed 100 GSM8K predictions and a readable 59.00 score in their selected CUDA configurations. The vLLM Swift child exited zero, but its enclosing receipt failed while parsing a numeric string; the SGLang result requires the documented isolated 0.5.9 patch and the unpatched failure remains. The tested adapted Swift runtime does not certify the unchanged ff512877 runtime or the repository default stack. Exact-token parity and extra 1,319-sample analysis are outside this fixed example. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/eval/llm/vllm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/vllm.sh) | [Bounded result](cuda-evidence/eval-llm-gsm8k100-local.md) |
| [`examples/eval/llm/sglang.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm/sglang.sh) | [Bounded result](cuda-evidence/eval-llm-gsm8k100-local.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `eval-llm-gsm8k100-two-backends` | Qwen/Qwen2.5-1.5B-Instruct, OpenCompass GSM8K, 100 predictions per backend, BF16, one NVIDIA CUDA GPU per backend, Unchanged official scripts at Swift ff512877; tested task-local adapted Swift snapshot; isolated SGLang 0.5.9 dependency patch for that backend | Each public workflow produced 100 predictions and an accuracy of 59.00. Exact-token parity and extra sample analysis are outside the fixed scripts. | Fixed linked workflows pass at these two selected CUDA runtime configurations; no training state applies; no public performance claim; The adapted Swift runtime and SGLang dependency patch are not unchanged repository default pins. The vLLM enclosing step remains failed; earlier SGLang failures and all raw evidence remain preserved privately |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `eval-llm-gsm8k100-two-backends` | Original vllm.sh and sglang.sh each invoke swift eval --model Qwen/Qwen2.5-1.5B-Instruct --eval_backend OpenCompass --infer_backend BACKEND --eval_limit 100 --eval_dataset gsm8k; local asset resolution and runtime preparation are described in the evidence page | vLLM Swift child exited zero; its enclosing receipt failed at a numeric-string parser. Patched SGLang workflow exited zero with fallback 0. Both generated 100 predictions and readable metrics; earlier unpatched failure retained.; [batch summary](#adaptation-execution-eval-llm-gsm8k100-two-backends) |

<a id="adaptation-execution-eval-llm-gsm8k100-two-backends"></a>

### Selected adapted batch: eval-llm-gsm8k100-two-backends

Actual selected result: vLLM Swift child exited zero; its enclosing receipt failed at a numeric-string parser. Patched SGLang workflow exited zero with fallback 0. Both generated 100 predictions and readable metrics; earlier unpatched failure retained.. Fixed linked workflows pass at these two selected CUDA runtime configurations; no training state applies; no public performance claim.

Configuration: Qwen/Qwen2.5-1.5B-Instruct; OpenCompass GSM8K, 100 predictions per backend; BF16, one NVIDIA CUDA GPU per backend; Unchanged official scripts at Swift ff512877; tested task-local adapted Swift snapshot; isolated SGLang 0.5.9 dependency patch for that backend.

Reference and tolerance: Each public workflow produced 100 predictions and an accuracy of 59.00. Exact-token parity and extra sample analysis are outside the fixed scripts..

Actual tool / command boundary: Original vllm.sh and sglang.sh each invoke swift eval --model Qwen/Qwen2.5-1.5B-Instruct --eval_backend OpenCompass --infer_backend BACKEND --eval_limit 100 --eval_dataset gsm8k; local asset resolution and runtime preparation are described in the evidence page.

Limit: The adapted Swift runtime and SGLang dependency patch are not unchanged repository default pins. The vLLM enclosing step remains failed; earlier SGLang failures and all raw evidence remain preserved privately.

[Bounded local evidence](cuda-evidence/eval-llm-gsm8k100-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-pretrain"></a>

## Continued pretraining

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain)<br>[Separate adapted batch: pretrain-qwen-one-step](#adaptation-execution-pretrain-qwen-one-step)<br>[Separate adapted batch: pretrain-qwen-fp16-scaler](#adaptation-execution-pretrain-qwen-fp16-scaler) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-pretrain); batch detail pending | Historical reuse needs recheck against this repository. |


| Selected CUDA run |
|---|
| [Eight FP16 optimizer attempts and checkpoint reload](cuda-evidence/public-swift-pretrain-188171-134.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `pretrain-qwen-one-step` | Qwen2-0.5B, Four local rows, one optimizer update, 78 full-token labels, FP32, Swift 3a2aced / 4.5.2; tested Jittor/compat versions pending | Finite nonzero LoRA gradient/update, frozen base and independent CUDA checkpoint reload; numerical oracle pending | Bounded adapted L1/L3; L2/L4 unverified; Original larger model, BF16, multi-GPU and remote data untested; original official node did not pass here |
| `pretrain-qwen-fp16-scaler` | Qwen2-0.5B, Four public Q/A rows, FP32 weights with FP16 autocast; eight optimizer attempts, FP16, Swift 3a2aced / 4.5.2; Jittor 2.0.2; tested core/compat versions pending | Three actual overflow skips followed by five nonzero LoRA updates and independent CUDA checkpoint reload; independent numerical oracle pending | Bounded adapted L1/L3; L2/L4 unverified; Original upstream pretraining node was not directly run; relocated repository script not yet GPU revalidated; other models, precisions and multi-GPU untested |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `pretrain-qwen-one-step` | tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload; full original CLI pending | Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-pretrain-qwen-one-step) |
| `pretrain-qwen-fp16-scaler` | tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload; full original CLI pending | Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-pretrain-qwen-fp16-scaler) |

<a id="adaptation-execution-pretrain-qwen-one-step"></a>

### Selected adapted batch: pretrain-qwen-one-step

Actual selected result: Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1/L3; L2/L4 unverified.

Configuration: Qwen2-0.5B; Four local rows, one optimizer update, 78 full-token labels; FP32; Swift 3a2aced / 4.5.2; tested Jittor/compat versions pending.

Reference and tolerance: Finite nonzero LoRA gradient/update, frozen base and independent CUDA checkpoint reload; numerical oracle pending.

Actual tool / command boundary: tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_one_step_cuda_checkpoint_reload; full original CLI pending.

Limit: Original larger model, BF16, multi-GPU and remote data untested; original official node did not pass here.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/3f7fb64097494a983814f16c441e61e182dd183d). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-pretrain-qwen-fp16-scaler"></a>

### Selected adapted batch: pretrain-qwen-fp16-scaler

Actual selected result: Strict pytest 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1/L3; L2/L4 unverified.

Configuration: Qwen2-0.5B; Four public Q/A rows, FP32 weights with FP16 autocast; eight optimizer attempts; FP16; Swift 3a2aced / 4.5.2; Jittor 2.0.2; tested core/compat versions pending.

Reference and tolerance: Three actual overflow skips followed by five nonzero LoRA updates and independent CUDA checkpoint reload; independent numerical oracle pending.

Actual tool / command boundary: tools/test_public_swift_pretrain_cuda.py::test_public_swift_pretrain_fp16_default_scaler_cuda_checkpoint_reload; full original CLI pending.

Limit: Original upstream pretraining node was not directly run; relocated repository script not yet GPU revalidated; other models, precisions and multi-GPU untested.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/9bec7ce7336889dfe23e19cf419ba9f27e18388a). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-multimodal"></a>

## Joint multimodal fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

<a id="history-examples-train-multimodal"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/multimodal/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/infer.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | Each backend loaded its step-2 checkpoint and streamed up to eight tokens for one OCR sample. The texts differed and were incomplete. Formula accuracy remains unverified. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-base-to-chat"></a>

## Base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-base-to-chat) |

<a id="examples-infer-transformers"></a>

## Transformers inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Earlier Qwen2.5-1.5B FP32 configuration; separate fixed bert.sh CUDA case with two public inputs | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers)<br>[Separate adapted batch: transformers-selected-fp32](#adaptation-execution-transformers-selected-fp32)<br>[Separate adapted batch: transformers-bert-official-cuda](#adaptation-execution-transformers-bert-official-cuda) | The fixed bert.sh CUDA functional case passed with labels 1,0. The earlier Qwen2.5 FP32 record remains historical. Five other linked scripts lack current official-entry evidence; numerical L2 and performance are not claimed for bert.sh. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers); batch detail pending | Historical reuse needs recheck against this repository. |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/transformers/bert.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers/bert.sh) | [Bounded result](cuda-evidence/transformers-bert-official-local.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `transformers-selected-fp32` | Qwen2.5-1.5B, Selected single-GPU generation and KV; input and original node ID pending, FP32, Swift ff512877; tested core/compat versions pending | 232/232 cross-backend arrays compared; original tolerance pending | Bounded L1/L2 record; training and performance not claimed; Other inference engines, models, precisions and current default pins not implied |
| `transformers-bert-official-cuda` | BERT classifier with the original swift/test_bert adapter, Original bert.sh inputs: two Chinese classification strings; expected labels 1, 0, BF16 model on one NVIDIA CUDA GPU, Fixed official Swift ff512877; task-local Jittor compatibility runtime | Both original labels matched in order; independent same-invocation logit parity was not measured | Fixed bert.sh functional case passed; numerical L2 and performance not claimed, inference training state not applicable; Five other scripts in the linked directory remain unverified; prior Qwen2.5 FP32 record is separate |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `transformers-selected-fp32` | Original test tool and complete command pending | Bounded FP32 inference/KV record passed; [batch summary](#adaptation-execution-transformers-selected-fp32) |
| `transformers-bert-official-cuda` | Original swift infer --adapters swift/test_bert --truncation_strategy right --max_length 512 | Public CLI, two model outputs and runner exited zero; actual CUDA and no swallowed fallback verified; [batch summary](#adaptation-execution-transformers-bert-official-cuda) |

<a id="adaptation-execution-transformers-selected-fp32"></a>

### Selected adapted batch: transformers-selected-fp32

Actual selected result: Bounded FP32 inference/KV record passed. Bounded L1/L2 record; training and performance not claimed.

Configuration: Qwen2.5-1.5B; Selected single-GPU generation and KV; input and original node ID pending; FP32; Swift ff512877; tested core/compat versions pending.

Reference and tolerance: 232/232 cross-backend arrays compared; original tolerance pending.

Actual tool / command boundary: Original test tool and complete command pending.

Limit: Other inference engines, models, precisions and current default pins not implied.

[Fixed earlier public task record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-transformers). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-transformers-bert-official-cuda"></a>

### Selected adapted batch: transformers-bert-official-cuda

Actual selected result: Public CLI, two model outputs and runner exited zero; actual CUDA and no swallowed fallback verified. Fixed bert.sh functional case passed; numerical L2 and performance not claimed, inference training state not applicable.

Configuration: BERT classifier with the original swift/test_bert adapter; Original bert.sh inputs: two Chinese classification strings; expected labels 1, 0; BF16 model on one NVIDIA CUDA GPU; Fixed official Swift ff512877; task-local Jittor compatibility runtime.

Reference and tolerance: Both original labels matched in order; independent same-invocation logit parity was not measured.

Actual tool / command boundary: Original swift infer --adapters swift/test_bert --truncation_strategy right --max_length 512.

Limit: Five other scripts in the linked directory remain unverified; prior Qwen2.5 FP32 record is separate.

[Bounded local evidence](cuda-evidence/transformers-bert-official-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-sglang"></a>

## SGLang inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)


<a id="cuda-4090-examples-infer-sglang"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/infer/sglang/distill_qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/distill_qwen3_235b.sh) | Insufficient hardware | Unquantized 235B BF16 weights require about 438 GiB. With no parameter offload in the recipe, this exceeds about 192 GiB across eight cards. |
| [`examples/infer/sglang/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/mtp.sh) | Insufficient hardware | [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) has 106B parameters. The original SGLang MTP launch uses no quantization or offload. The BF16 weights alone require about 197.4 GiB. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Original Qwen2.5-1.5B-Instruct single-GPU demo and Qwen3-8B two-GPU TP, BF16 | Verified · 2 configurations | [Jittor CUDA demo evidence](cuda-evidence/sglang-demo-201406.md)<br>[TP](cuda-evidence/sglang-tp-201477.md) | The adapted demo returned streamed text. The adapted two-GPU TP returned 2000 nonempty responses on the same ordered inputs as the native control. The evidence records both runtime configurations. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#sglang-inference)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/sglang/demo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/demo.sh) | [Bounded result](cuda-evidence/sglang-demo-201406.md) |
| [`examples/infer/sglang/tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/tp.sh) | [Bounded result](cuda-evidence/sglang-tp-201477.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `sglang-demo-201406` | Qwen2.5-1.5B-Instruct, Official interactive Who are you? prompt with streaming and a 2048-token limit, BF16 on one RTX 4090, Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6 | Single-GPU native PyTorch control, with a nonempty streamed reply in each functional run | Selected CUDA streaming workflow passed functional acceptance; Scope is the adapted single-GPU configuration. TP, default pins and performance have separate validation scopes |
| `sglang-tp-201477` | Qwen3-8B, 2000 Chinese Alpaca GPT-4 validation requests, 8192-token context, 2048-token generation limit, BF16 on two RTX 4090 GPUs, Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6 | Native PyTorch two-GPU control, with 2000 nonempty replies per backend and identical ordered inputs and labels | Selected CUDA two-GPU TP workflow and input equality passed; Scope is the adapted run. Sampled text equality and performance have separate validation scopes |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `sglang-demo-201406` | Build and check the SM89 kernel in the same Slurm step, then run the official demo.sh | The formal single-GPU step completed with a nonempty streamed reply from the original model and exit 0; [batch summary](#adaptation-execution-sglang-demo-201406) |
| `sglang-tp-201477` | Build and check the SM89 kernel in the same Slurm step, then run the official tp.sh | Both TP ranks completed, Jittor returned 2000 nonempty responses and the step exited zero; [batch summary](#adaptation-execution-sglang-tp-201477) |

<a id="adaptation-execution-sglang-demo-201406"></a>

### Selected adapted batch: sglang-demo-201406

Actual selected result: The formal single-GPU step completed with a nonempty streamed reply from the original model and exit 0. Selected CUDA streaming workflow passed functional acceptance.

Configuration: Qwen2.5-1.5B-Instruct; Official interactive Who are you? prompt with streaming and a 2048-token limit; BF16 on one RTX 4090; Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6.

Reference and tolerance: Single-GPU native PyTorch control, with a nonempty streamed reply in each functional run.

Actual tool / command boundary: Build and check the SM89 kernel in the same Slurm step, then run the official demo.sh.

Limit: Scope is the adapted single-GPU configuration. TP, default pins and performance have separate validation scopes.

[Bounded local evidence](cuda-evidence/sglang-demo-201406.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-sglang-tp-201477"></a>

### Selected adapted batch: sglang-tp-201477

Actual selected result: Both TP ranks completed, Jittor returned 2000 nonempty responses and the step exited zero. Selected CUDA two-GPU TP workflow and input equality passed.

Configuration: Qwen3-8B; 2000 Chinese Alpaca GPT-4 validation requests, 8192-token context, 2048-token generation limit; BF16 on two RTX 4090 GPUs; Swift ff512877, Jittor and compatibility runtime 2.0.2 with CUDA 13.0, SGLang 0.4.6.

Reference and tolerance: Native PyTorch two-GPU control, with 2000 nonempty replies per backend and identical ordered inputs and labels.

Actual tool / command boundary: Build and check the SM89 kernel in the same Slurm step, then run the official tp.sh.

Limit: Scope is the adapted run. Sampled text equality and performance have separate validation scopes.

[Bounded local evidence](cuda-evidence/sglang-tp-201477.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-lmdeploy"></a>

## LMDeploy inference

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B BF16, InternVL2.5-1B FP16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 2 configurations | [Official LMDeploy CUDA evidence](cuda-evidence/lmdeploy-official-cuda.en.md)<br>[Separate adapted batch: lmdeploy-official-batch-ddp](#adaptation-execution-lmdeploy-official-batch-ddp)<br>[Separate adapted batch: lmdeploy-official-mllm-tp](#adaptation-execution-lmdeploy-official-mllm-tp) | Both fixed scripts completed 1,000 original inputs in the same order as the native CUDA baselines. The text probe matched independent PyTorch CUDA first tokens. The multimodal candidate runs Jittor CUDA vision encoding in a separate process and uses native TurboMind for TP=2 generation. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/lmdeploy/batch_ddp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/batch_ddp.sh) | [Verified](cuda-evidence/lmdeploy-official-cuda.en.md#batch-ddp) |
| [`examples/infer/lmdeploy/mllm_tp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy/mllm_tp.sh) | [Verified](cuda-evidence/lmdeploy-official-cuda.en.md#mllm-tp) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `lmdeploy-official-batch-ddp` | Qwen2.5-1.5B-Instruct, 1,000 original Chinese Alpaca inputs, BF16, four RTX 4090 GPUs, DDP, Pinned Swift ff512877, LMDeploy 0.9.2.post1, task-local Jittor 2.0.2 | Native CUDA input order comparison and 4 of 4 independent PyTorch CUDA first-token matches | Selected CUDA inference passed with source inputs and complete outputs; Scope covers the recorded model, inputs, topology and TurboMind backend |
| `lmdeploy-official-mllm-tp` | InternVL2.5-1B, 1,000 original CAPTCHA images with their original prompts, FP16, two RTX 4090 GPUs, TP, Pinned Swift ff512877, LMDeploy 0.8.0, task-local Jittor 2.0.2 | Native PyTorch CUDA vision encoder and TurboMind baseline with image order and preprocessing comparison | Selected CUDA inference passed with source inputs and complete outputs; Jittor vision encoding and native TurboMind generation run in separate processes |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `lmdeploy-official-batch-ddp` | Pinned batch_ddp.sh and separate first-token probe | Both runtimes produced 1,000 results; [batch summary](#adaptation-execution-lmdeploy-official-batch-ddp) |
| `lmdeploy-official-mllm-tp` | Pinned mllm_tp.sh and CPU preprocessing probe | Both runtimes produced 1,000 results; [batch summary](#adaptation-execution-lmdeploy-official-mllm-tp) |

<a id="adaptation-execution-lmdeploy-official-batch-ddp"></a>

### Selected adapted batch: lmdeploy-official-batch-ddp

Actual selected result: Both runtimes produced 1,000 results. Selected CUDA inference passed with source inputs and complete outputs.

Configuration: Qwen2.5-1.5B-Instruct; 1,000 original Chinese Alpaca inputs; BF16, four RTX 4090 GPUs, DDP; Pinned Swift ff512877, LMDeploy 0.9.2.post1, task-local Jittor 2.0.2.

Reference and tolerance: Native CUDA input order comparison and 4 of 4 independent PyTorch CUDA first-token matches.

Actual tool / command boundary: Pinned batch_ddp.sh and separate first-token probe.

Limit: Scope covers the recorded model, inputs, topology and TurboMind backend.

[Bounded local evidence](cuda-evidence/lmdeploy-official-cuda.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-lmdeploy-official-mllm-tp"></a>

### Selected adapted batch: lmdeploy-official-mllm-tp

Actual selected result: Both runtimes produced 1,000 results. Selected CUDA inference passed with source inputs and complete outputs.

Configuration: InternVL2.5-1B; 1,000 original CAPTCHA images with their original prompts; FP16, two RTX 4090 GPUs, TP; Pinned Swift ff512877, LMDeploy 0.8.0, task-local Jittor 2.0.2.

Reference and tolerance: Native PyTorch CUDA vision encoder and TurboMind baseline with image order and preprocessing comparison.

Actual tool / command boundary: Pinned mllm_tp.sh and CPU preprocessing probe.

Limit: Jittor vision encoding and native TurboMind generation run in separate processes.

[Bounded local evidence](cuda-evidence/lmdeploy-official-cuda.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-deploy-lora"></a>

## LoRA serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

<a id="history-examples-deploy-lora"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/deploy/lora/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/server.sh) | `Qwen/Qwen2.5-7B-Instruct` | Two LoRA adapters, three HTTP requests and an eight-token limit per request. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16, two official LoRA adapters, vLLM, one RTX 4090 | Verified · 1 configuration | [Official three-route CUDA evidence](cuda-evidence/lora-deploy-201829.md)<br>[Earlier Transformers evidence](cuda-evidence/lora-service-local.md) | The official server and client passed all three routes against a native PyTorch baseline at a 32,768-token context limit. Verification covers model routing and generated responses with a task-local runtime patch. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/deploy/lora/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/server.sh) | [Bounded result](cuda-evidence/lora-deploy-201829.md) |
| [`examples/deploy/lora/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora/client.py) | [Bounded result](cuda-evidence/lora-deploy-201829.md) |

The server and client entrypoints share one tested service configuration; they do not add two configuration passes.

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-lora) |

<a id="examples-app"></a>

## Interactive applications

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Five pinned Swift app scripts on one RTX 4090 per run with vLLM or SGLang | Verified · 5 configurations | [CUDA app comparison](cuda-evidence/app-qwen2-loopback-local.en.md) | Each entrypoint completed one Gradio interaction with the same reply in PyTorch and Jittor. The multimodal case used one image. The evidence covers the recorded runtime settings and payloads. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `app-qwen2-loopback` | Qwen2-0.5B, One local prompt; public swift app --base_url connected to a local streaming service; max_new_tokens=8, Tested effective precision pending public evidence, Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default pins not implied | Nonempty streaming response, server-side CUDA and fallback 0 established; no independent PyTorch numerical comparison | Bounded L1/L4 for this selected configuration; L2 not established; L3 not applicable to inference; Covers one input per pinned entrypoint, including one image for the multimodal app. Video, maximum-size multimodal inputs, logits and worker fallback counts remain unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `app-qwen2-loopback` | Public swift app --base_url; task-local test_swift_app_local::test_swift_app_loopback_chat; full original machine-specific command retained privately | The earlier local loopback recorded zero fallback. The five pinned app entrypoints produced matching Gradio replies in independent native and Jittor single-GPU runs; [batch summary](#adaptation-execution-app-qwen2-loopback) |

<a id="adaptation-execution-app-qwen2-loopback"></a>

### Selected adapted batch: app-qwen2-loopback

Actual selected result: The earlier local loopback recorded zero fallback. The five pinned app entrypoints produced matching Gradio replies in independent native and Jittor single-GPU runs. Bounded L1/L4 for this selected configuration; L2 not established; L3 not applicable to inference.

Configuration: Qwen2-0.5B; One local prompt; public swift app --base_url connected to a local streaming service; max_new_tokens=8; Tested effective precision pending public evidence; Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default pins not implied.

Reference and tolerance: Nonempty streaming response, server-side CUDA and fallback 0 established; no independent PyTorch numerical comparison.

Actual tool / command boundary: Public swift app --base_url; task-local test_swift_app_local::test_swift_app_loopback_chat; full original machine-specific command retained privately.

Limit: Covers one input per pinned entrypoint, including one image for the multimodal app. Video, maximum-size multimodal inputs, logits and worker fallback counts remain unverified.

[Bounded local evidence](cuda-evidence/app-qwen2-loopback-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-export-quantize"></a>

## Quantized model export

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | BNB NF4, GPTQ, FP8 and AWQ; see script-specific configurations below; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Partially verified | [Published entrypoint evidence](#quantization-entrypoint-evidence) | Published CUDA results cover 15/18 pinned scripts in the recorded configurations. Missing accepted CUDA evidence: `awq.sh`, `moe/awq.sh`, `moe/gptq.sh`. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


<a id="quantization-entrypoint-evidence"></a>

Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/export/quantize/bert/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/bnb.sh) | [Bounded result](cuda-evidence/quantize-bnb-bert-local.md) |
| [`examples/export/quantize/bert/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bert/gptq.sh) | [Merge, 4-bit export and reload passed with cuDNN SDPA](cuda-evidence/quantize-gptq-bert-local.md#cudnn-sdpa) · [Separate unit test · 500 held-out samples](validation-d-export-bert-gptq-original-20261205.md) |
| [`examples/export/quantize/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/bnb.sh) | [Bounded result](cuda-evidence/quantize-bnb-qwen25-local.md) |
| [`examples/export/quantize/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/fp8.sh) | [Qwen2.5-3B-Instruct FP8 export passed](cuda-evidence/quantize-fp8-qwen25-local.md) · [Separate unit test · perplexity on 512 samples](validation-d-export-fp8-native-20261205.md) |
| [`examples/export/quantize/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq.sh) | [Bounded result](cuda-evidence/quantize-gptq-qwen25-local.md) |
| [`examples/export/quantize/gptq_v2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/gptq_v2.sh) | [Bounded result](cuda-evidence/quantize-gptqv2-qwen25-local.md) |
| [`examples/export/quantize/mllm/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/bnb.sh) | [Bounded result](cuda-evidence/quantize-bnb-qwen25vl-local.md) |
| [`examples/export/quantize/mllm/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/fp8.sh) | [Bounded result](cuda-evidence/quantize-fp8-qwen35-local.md) |
| [`examples/export/quantize/mllm/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/gptq.sh) | [Bounded result](cuda-evidence/quantize-gptq-qwen25vl-local.md#decord) |
| [`examples/export/quantize/mllm/awq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/mllm/awq.sh) | [Bounded result](cuda-evidence/quantize-awq-qwen25vl-local.md#decord-fp16) |
| [`examples/export/quantize/moe/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/bnb.sh) | [Bounded result](cuda-evidence/quantize-bnb-qwen3-moe-local.md#cudnn-sdpa-dequant-linear-expert-sync) |
| [`examples/export/quantize/moe/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/moe/fp8.sh) | [Bounded result](cuda-evidence/quantize-fp8-qwen3-moe-local.md#dual-rtx-4090-cudnn-sdpa-expert-sync) |
| [`examples/export/quantize/omni/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/omni/gptq.sh) | [Bounded result](cuda-evidence/quantize-gptq-qwen25omni-local.md#dual-rtx-4090-export-decord-single-gpu-reload) |
| [`examples/export/quantize/reward_model/bnb.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/bnb.sh) | [Bounded result](cuda-evidence/quantize-bnb-reward-local.md) |
| [`examples/export/quantize/reward_model/gptq.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize/reward_model/gptq.sh) | [Bounded result](cuda-evidence/quantize-gptq-reward-local.md) |

BERT GPTQ still shows numerical differences with default FlashAttention. The additional broad regression after FP8 export failed. The 12 focused checks passed. Independent unit tests add quality evidence without increasing script coverage.

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `quantize-bnb-qwen2-nf4` | Qwen2-0.5B, Fixed five-token input; complete local model replaces the pointer-only original Qwen2.5-1.5B, BNB 4-bit NF4 with double quantization, Swift ff512877 / 4.5.2; isolated Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3 | Independent native Torch/BitsAndBytes on CUDA: mean absolute error 0.061785 <= 0.10, relative L2 0.016716 <= 0.10, Top-10 overlap 10 >= 8 | Bounded L1/L2/L4; L3 does not apply to export-only workflow; Original Qwen2.5-1.5B has a separate bounded batch below; AWQ/GPTQ/FP8, other models and performance remain unverified; native and adapted BNB/Triton versions differ; no whole-task pass claim |
| `quantize-bnb-qwen25-nf4` | Qwen2.5-1.5B-Instruct, The original bnb.sh model and one fixed five-token input; a complete local copy of the public weights, BNB 4-bit NF4 with double quantization, Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3 | Independent native Torch/BitsAndBytes CUDA: mean absolute logit error 0.027776 <= 0.10, relative L2 0.011126 <= 0.10, Top-10 overlap 10 >= 8 | Bounded L1/L2/L4 for the original bnb.sh Qwen2.5-1.5B recipe; L3 does not apply to export-only workflow; The literal shell script was not executed unchanged; at that batch 17 other scripts in the linked directory were unverified; other models and performance remain unverified; no whole-task pass claim |
| `quantize-gptqv2-qwen25` | Qwen2.5-1.5B-Instruct, Original Chinese and English Alpaca CSV inputs, 500 rows each; 256 quantization samples and a fixed five-token inference input, GPTQ v2 4-bit export; BF16 persisted reload, Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch reference | Independent native Torch CUDA on the same input: mean absolute logit error 0.016019 <= 0.10, relative L2 0.006035 <= 0.10, Top-10 overlap 10 >= 8 | Bounded L1/L2/L4 for the original gptq_v2.sh model and data; L3 does not apply to export-only workflow; Literal shell script was not run unchanged; a separate FP16 reload diagnostic failed under BF16 export and is not acceptance precision. Four official scripts now have bounded evidence; the other 14 and whole-row support remain unverified |
| `quantize-gptq-qwen25` | Complete local copy of the original public Qwen2.5-1.5B-Instruct model, Original Chinese and English Alpaca calibration data, 500 rows each; 256 samples, batch 1, max_length 2048; same fixed five-token reload input, GPTQ 4-bit export with persisted BF16 reload, Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA | Same-input independent native Torch CUDA: mean absolute logit error 0.015472 <= 0.10, relative L2 0.005839 <= 0.10, Top-10 overlap 10 >= 8 | Bounded L1/L2/legacy workflow L4 for the original gptq.sh recipe; export-only L3 does not apply; public performance unmeasured; Literal shell script was not run unchanged; earlier post-export disk-quota failure and separate FP16 reload diagnostic failure are retained, while FP16 was not the acceptance precision. No whole-row pass |
| `quantize-gptq-reward` | Original public InternLM2-1.8B reward weights, Original Chinese and English Alpaca calibration data, 1000 rows each, plus 1000 Chinese validation rows; same token IDs on two fixed Chinese reference inputs, Reward-model GPTQ 4-bit; max_length 2048 and inference max_batch_size 16, Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA | Same-input independent native Torch CUDA: maximum absolute score error 0.000881 <= 0.08, relative L2 0.013053 <= 0.02, and matching ranking | Bounded L1/L2/legacy workflow L4 for the original reward_model/gptq.sh recipe; no training state, so L3 does not apply; public performance unmeasured; Original remote-ID shell was not run literally; seven tokenizer metadata IDs were corrected in the task-local view. Earlier reward BNB parser and out-of-range failures remain; other scripts and whole-row support are unverified |
| `quantize-bert-bnb-nf4` | Public Chinese BERT classifier and swift/test_bert LoRA adapter, Two fixed Chinese classification texts with matched tokenizer, tokens, masks and labels, BNB 4-bit NF4, Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3 | Independent native Torch/BitsAndBytes CUDA: maximum absolute logit error 0.004146 <= 0.08, relative L2 0.002840 <= 0.02, both labels equal | Bounded L1/L2/L4 for this BERT BNB configuration; L3 not applicable without training state; The shell script was not executed literally; only bert/bnb.sh is covered. At that batch 16 other scripts in the 18-script directory were unverified; no whole-row pass claim |
| `quantize-bnb-reward-nf4` | Original public Shanghai_AI_Laboratory/internlm2-1_8b-reward weights, First 1000 public alpaca-gpt4-data-zh rows with max_batch_size 16; two fixed Chinese texts for independent numerical comparison, BNB int4 NF4, Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; independent native Torch/BitsAndBytes CUDA | Independent native Torch scores on the same two texts: maximum absolute difference 0.000434 <= 0.08, relative L2 0.002523 <= 0.02, ranking unchanged | Bounded L1/L2/L4 for the selected reward_model/bnb.sh recipe; L3 not applicable without training state; Local tokenizer remaps seven reward special tokens to original reserved IDs without changing model weights; the shell file was not executed literally. At that batch the other 15 official scripts in the directory were unverified; whole row stays partial |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `quantize-bnb-qwen2-nf4` | Public swift export --quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true; caller supplies model and output directories; full task-local runner is not published | Selected one-GPU CUDA export, persisted reload and numerical comparison passed; structure tests 1409 passed, 4 skipped; earlier failures retained; [batch summary](#adaptation-execution-quantize-bnb-qwen2-nf4) |
| `quantize-bnb-qwen25-nf4` | Public swift export with the original BNB flags; explicit --model_type qwen2 --template qwen2_5 disambiguate the local model path; complete task-local runner is not published | The selected one-GPU CUDA export, persisted artifact reload and numerical comparison passed; earlier path and template preflight failures are retained; [batch summary](#adaptation-execution-quantize-bnb-qwen25-nf4) |
| `quantize-gptqv2-qwen25` | Public swift export --quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; full task-local runner remains private | Selected one-GPU CUDA native and adapted exports, persisted BF16 reloads, finite logits and numerical comparison passed; earlier failed attempts retained; [batch summary](#adaptation-execution-quantize-gptqv2-qwen25) |
| `quantize-gptq-qwen25` | Public swift export --quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; complete task-local runner retained privately | Selected one-GPU CUDA native and adapted exports and persisted BF16 reloads exited 0; all 151936 logits on each side were finite and the numerical comparison passed; [batch summary](#adaptation-execution-quantize-gptq-qwen25) |
| `quantize-gptq-reward` | Public swift export --quant_method gptq --quant_bits 4 --max_length 2048 followed by swift infer --max_batch_size 16; verified local copies replace the original public data IDs; complete task-local runner retained privately | Selected one-GPU CUDA native and adapted exports, persisted reloads and inference exited 0; 1000 valid Chinese-validation JSONL rows and the independent score comparison passed; [batch summary](#adaptation-execution-quantize-gptq-reward) |
| `quantize-bert-bnb-nf4` | Public swift export merged LoRA, exported with --quant_bits 4 --quant_method bnb, then swift infer; local path set seq_cls, dummy template and two labels; machine-specific runner retained privately | Selected one-GPU CUDA merge, export, persisted reload, two-text inference and native numerical comparison exited 0; fallback 0; [batch summary](#adaptation-execution-quantize-bert-bnb-nf4) |
| `quantize-bnb-reward-nf4` | Public swift export --quant_bits 4 --quant_method bnb followed by swift infer --val_dataset <public dataset>#1000 --max_batch_size 16; complete local public model, data and derived tokenizer paths replace remote IDs; full task-local command retained privately | One-GPU CUDA persisted reload, numerical comparison and public infer with 1000 valid JSONL rows exited zero; fallback 0; two earlier failures retained; [batch summary](#adaptation-execution-quantize-bnb-reward-nf4) |

<a id="adaptation-execution-quantize-bnb-qwen2-nf4"></a>

### Selected adapted batch: quantize-bnb-qwen2-nf4

Actual selected result: Selected one-GPU CUDA export, persisted reload and numerical comparison passed; structure tests 1409 passed, 4 skipped; earlier failures retained. Bounded L1/L2/L4; L3 does not apply to export-only workflow.

Configuration: Qwen2-0.5B; Fixed five-token input; complete local model replaces the pointer-only original Qwen2.5-1.5B; BNB 4-bit NF4 with double quantization; Swift ff512877 / 4.5.2; isolated Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3.

Reference and tolerance: Independent native Torch/BitsAndBytes on CUDA: mean absolute error 0.061785 <= 0.10, relative L2 0.016716 <= 0.10, Top-10 overlap 10 >= 8.

Actual tool / command boundary: Public swift export --quant_method bnb --quant_bits 4 --bnb_4bit_quant_type nf4 --bnb_4bit_use_double_quant true; caller supplies model and output directories; full task-local runner is not published.

Limit: Original Qwen2.5-1.5B has a separate bounded batch below; AWQ/GPTQ/FP8, other models and performance remain unverified; native and adapted BNB/Triton versions differ; no whole-task pass claim.

[Bounded local evidence](cuda-evidence/quantize-bnb-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-bnb-qwen25-nf4"></a>

### Selected adapted batch: quantize-bnb-qwen25-nf4

Actual selected result: The selected one-GPU CUDA export, persisted artifact reload and numerical comparison passed; earlier path and template preflight failures are retained. Bounded L1/L2/L4 for the original bnb.sh Qwen2.5-1.5B recipe; L3 does not apply to export-only workflow.

Configuration: Qwen2.5-1.5B-Instruct; The original bnb.sh model and one fixed five-token input; a complete local copy of the public weights; BNB 4-bit NF4 with double quantization; Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3.

Reference and tolerance: Independent native Torch/BitsAndBytes CUDA: mean absolute logit error 0.027776 <= 0.10, relative L2 0.011126 <= 0.10, Top-10 overlap 10 >= 8.

Actual tool / command boundary: Public swift export with the original BNB flags; explicit --model_type qwen2 --template qwen2_5 disambiguate the local model path; complete task-local runner is not published.

Limit: The literal shell script was not executed unchanged; at that batch 17 other scripts in the linked directory were unverified; other models and performance remain unverified; no whole-task pass claim.

[Bounded local evidence](cuda-evidence/quantize-bnb-qwen25-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-gptqv2-qwen25"></a>

### Selected adapted batch: quantize-gptqv2-qwen25

Actual selected result: Selected one-GPU CUDA native and adapted exports, persisted BF16 reloads, finite logits and numerical comparison passed; earlier failed attempts retained. Bounded L1/L2/L4 for the original gptq_v2.sh model and data; L3 does not apply to export-only workflow.

Configuration: Qwen2.5-1.5B-Instruct; Original Chinese and English Alpaca CSV inputs, 500 rows each; 256 quantization samples and a fixed five-token inference input; GPTQ v2 4-bit export; BF16 persisted reload; Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch reference.

Reference and tolerance: Independent native Torch CUDA on the same input: mean absolute logit error 0.016019 <= 0.10, relative L2 0.006035 <= 0.10, Top-10 overlap 10 >= 8.

Actual tool / command boundary: Public swift export --quant_method gptq_v2 --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; full task-local runner remains private.

Limit: Literal shell script was not run unchanged; a separate FP16 reload diagnostic failed under BF16 export and is not acceptance precision. Four official scripts now have bounded evidence; the other 14 and whole-row support remain unverified.

[Bounded local evidence](cuda-evidence/quantize-gptqv2-qwen25-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-gptq-qwen25"></a>

### Selected adapted batch: quantize-gptq-qwen25

Actual selected result: Selected one-GPU CUDA native and adapted exports and persisted BF16 reloads exited 0; all 151936 logits on each side were finite and the numerical comparison passed. Bounded L1/L2/legacy workflow L4 for the original gptq.sh recipe; export-only L3 does not apply; public performance unmeasured.

Configuration: Complete local copy of the original public Qwen2.5-1.5B-Instruct model; Original Chinese and English Alpaca calibration data, 500 rows each; 256 samples, batch 1, max_length 2048; same fixed five-token reload input; GPTQ 4-bit export with persisted BF16 reload; Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA.

Reference and tolerance: Same-input independent native Torch CUDA: mean absolute logit error 0.015472 <= 0.10, relative L2 0.005839 <= 0.10, Top-10 overlap 10 >= 8.

Actual tool / command boundary: Public swift export --quant_method gptq --quant_bits 4 --quant_n_samples 256 --quant_batch_size 1 --max_length 2048; explicit --model_type qwen2 --template qwen2_5 for the verified local model copy; complete task-local runner retained privately.

Limit: Literal shell script was not run unchanged; earlier post-export disk-quota failure and separate FP16 reload diagnostic failure are retained, while FP16 was not the acceptance precision. No whole-row pass.

[Bounded local evidence](cuda-evidence/quantize-gptq-qwen25-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-gptq-reward"></a>

### Selected adapted batch: quantize-gptq-reward

Actual selected result: Selected one-GPU CUDA native and adapted exports, persisted reloads and inference exited 0; 1000 valid Chinese-validation JSONL rows and the independent score comparison passed. Bounded L1/L2/legacy workflow L4 for the original reward_model/gptq.sh recipe; no training state, so L3 does not apply; public performance unmeasured.

Configuration: Original public InternLM2-1.8B reward weights; Original Chinese and English Alpaca calibration data, 1000 rows each, plus 1000 Chinese validation rows; same token IDs on two fixed Chinese reference inputs; Reward-model GPTQ 4-bit; max_length 2048 and inference max_batch_size 16; Fixed Swift ff512877 / 4.5.2; isolated Jittor source commit 31181733; independent native Torch CUDA.

Reference and tolerance: Same-input independent native Torch CUDA: maximum absolute score error 0.000881 <= 0.08, relative L2 0.013053 <= 0.02, and matching ranking.

Actual tool / command boundary: Public swift export --quant_method gptq --quant_bits 4 --max_length 2048 followed by swift infer --max_batch_size 16; verified local copies replace the original public data IDs; complete task-local runner retained privately.

Limit: Original remote-ID shell was not run literally; seven tokenizer metadata IDs were corrected in the task-local view. Earlier reward BNB parser and out-of-range failures remain; other scripts and whole-row support are unverified.

[Bounded local evidence](cuda-evidence/quantize-gptq-reward-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-bert-bnb-nf4"></a>

### Selected adapted batch: quantize-bert-bnb-nf4

Actual selected result: Selected one-GPU CUDA merge, export, persisted reload, two-text inference and native numerical comparison exited 0; fallback 0. Bounded L1/L2/L4 for this BERT BNB configuration; L3 not applicable without training state.

Configuration: Public Chinese BERT classifier and swift/test_bert LoRA adapter; Two fixed Chinese classification texts with matched tokenizer, tokens, masks and labels; BNB 4-bit NF4; Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; native Torch 2.11 with BNB 0.50.2, adapted BNB 0.43.3.

Reference and tolerance: Independent native Torch/BitsAndBytes CUDA: maximum absolute logit error 0.004146 <= 0.08, relative L2 0.002840 <= 0.02, both labels equal.

Actual tool / command boundary: Public swift export merged LoRA, exported with --quant_bits 4 --quant_method bnb, then swift infer; local path set seq_cls, dummy template and two labels; machine-specific runner retained privately.

Limit: The shell script was not executed literally; only bert/bnb.sh is covered. At that batch 16 other scripts in the 18-script directory were unverified; no whole-row pass claim.

[Bounded local evidence](cuda-evidence/quantize-bnb-bert-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-quantize-bnb-reward-nf4"></a>

### Selected adapted batch: quantize-bnb-reward-nf4

Actual selected result: One-GPU CUDA persisted reload, numerical comparison and public infer with 1000 valid JSONL rows exited zero; fallback 0; two earlier failures retained. Bounded L1/L2/L4 for the selected reward_model/bnb.sh recipe; L3 not applicable without training state.

Configuration: Original public Shanghai_AI_Laboratory/internlm2-1_8b-reward weights; First 1000 public alpaca-gpt4-data-zh rows with max_batch_size 16; two fixed Chinese texts for independent numerical comparison; BNB int4 NF4; Swift ff512877 / 4.5.2; Jittor adaptation commit 1b215ccc; independent native Torch/BitsAndBytes CUDA.

Reference and tolerance: Independent native Torch scores on the same two texts: maximum absolute difference 0.000434 <= 0.08, relative L2 0.002523 <= 0.02, ranking unchanged.

Actual tool / command boundary: Public swift export --quant_bits 4 --quant_method bnb followed by swift infer --val_dataset <public dataset>#1000 --max_batch_size 16; complete local public model, data and derived tokenizer paths replace remote IDs; full task-local command retained privately.

Limit: Local tokenizer remaps seven reward special tokens to original reserved IDs without changing model weights; the shell file was not executed literally. At that batch the other 15 official scripts in the directory were unverified; whole row stays partial.

[Bounded local evidence](cuda-evidence/quantize-bnb-reward-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-rlhf-opsd"></a>

## OPSD on-policy distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-opsd) |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e); separate selected Qwen2-0.5B FP32 batch on Swift ff512877 and Jittor/compat 507742d | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh)<br>[Separate adapted batch: cpo-qwen2-four-step](#adaptation-execution-cpo-qwen2-four-step) | Historical status refers to the earlier selected configuration. The separate current-pin batch covers only local FP32 four-step CPO; the earlier enclosing step failed at its old oracle. Original 7B/BF16/two-GPU/remote recipe remains unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-cpo-sh); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `cpo-qwen2-four-step` | Qwen2-0.5B, Four local preference rows; public CPO sigmoid CLI, partial run and resume to four steps, FP32, Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime | Independent native PyTorch on the captured first batch, with public CPO dropout disabled; chosen/rejected logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01 | Bounded adapted L1/L2/L3/L4 for this selected configuration only; The original 7B, BF16, two-GPU DeepSpeed and remote dataset recipe is untested; this does not certify the full official task |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `cpo-qwen2-four-step` | Public swift rlhf CPO partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately | Both public CLI subprocesses exited 0; corrected independent Torch oracle exited 0; the enclosing earlier step failed at the old oracle and remains failed; fallback 0; [batch summary](#adaptation-execution-cpo-qwen2-four-step) |

<a id="adaptation-execution-cpo-qwen2-four-step"></a>

### Selected adapted batch: cpo-qwen2-four-step

Actual selected result: Both public CLI subprocesses exited 0; corrected independent Torch oracle exited 0; the enclosing earlier step failed at the old oracle and remains failed; fallback 0. Bounded adapted L1/L2/L3/L4 for this selected configuration only.

Configuration: Qwen2-0.5B; Four local preference rows; public CPO sigmoid CLI, partial run and resume to four steps; FP32; Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime.

Reference and tolerance: Independent native PyTorch on the captured first batch, with public CPO dropout disabled; chosen/rejected logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01.

Actual tool / command boundary: Public swift rlhf CPO partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately.

Limit: The original 7B, BF16, two-GPU DeepSpeed and remote dataset recipe is untested; this does not certify the full official task.

[Bounded local evidence](cuda-evidence/cpo-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-rlhf-kto-sh"></a>

## KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-kto-sh) |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO mixed preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-mpo-sh) |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-orpo-sh) |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B, Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e); separate selected Qwen2-0.5B FP32 batch on Swift ff512877 and Jittor/compat 507742d | Historical pass · 2 configs | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh)<br>[Separate adapted batch: simpo-qwen2-four-step](#adaptation-execution-simpo-qwen2-four-step) | Historical status refers to earlier selected configurations. The separate current-pin batch covers only local FP32 four-step public-default CPO-SimPO (cpo_alpha=1); the earlier preflight failed. Pure cpo_alpha=0 SimPO and the original 3B/BF16/two-GPU/remote recipe remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-rlhf-simpo-sh); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `simpo-qwen2-four-step` | Qwen2-0.5B, Four local preference rows; public SimPO-routed CLI, partial run and resume to four steps, FP32, Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime | Independent native PyTorch on the captured first batch; SimPO beta 2 gamma 1 average-logprob margin plus public-default cpo_alpha 1 chosen NLL; logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01 | Bounded adapted L1/L2/L3/L4 for this selected configuration only; Pure cpo_alpha 0 SimPO and the original 3B, BF16, two-GPU DeepSpeed and remote dataset recipe are untested; this does not certify the full official task |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `simpo-qwen2-four-step` | Public swift rlhf SimPO-routed partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately | Both public CLI subprocesses and independent Torch oracle exited 0; earlier preflight exit 2 preserved; fallback 0; [batch summary](#adaptation-execution-simpo-qwen2-four-step) |

<a id="adaptation-execution-simpo-qwen2-four-step"></a>

### Selected adapted batch: simpo-qwen2-four-step

Actual selected result: Both public CLI subprocesses and independent Torch oracle exited 0; earlier preflight exit 2 preserved; fallback 0. Bounded adapted L1/L2/L3/L4 for this selected configuration only.

Configuration: Qwen2-0.5B; Four local preference rows; public SimPO-routed CLI, partial run and resume to four steps; FP32; Swift ff512877; Jittor/compat 507742d; selected one-GPU CUDA runtime.

Reference and tolerance: Independent native PyTorch on the captured first batch; SimPO beta 2 gamma 1 average-logprob margin plus public-default cpo_alpha 1 chosen NLL; logits, loss and 96 clipped LoRA gradients within unchanged atol=0.002, rtol=0.01.

Actual tool / command boundary: Public swift rlhf SimPO-routed partial/resume CLI; task-local independent Torch oracle; complete original machine-specific commands are retained privately.

Limit: Pure cpo_alpha 0 SimPO and the original 3B, BF16, two-GPU DeepSpeed and remote dataset recipe are untested; this does not certify the full official task.

[Bounded local evidence](cuda-evidence/simpo-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-eval-train-eval"></a>

## Training with evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-train-eval) |

<a id="examples-eval-eval-url"></a>

## Online endpoint evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-0.5B-Instruct BF16 on one RTX 4090 per workflow, Swift ff512877 | Verified · 2 configurations | [Full ARC evidence](cuda-evidence/eval-url-arc-234026.en.md) · [GSM8K workflow and L2 evidence](cuda-evidence/eval-url-gsm8k-qwen25-l2-local.en.md) | Both pinned entrypoints passed. eval.sh scored 42.0% on 100 GSM8K questions. demo.py scored 57.13% on all 3,548 ARC test questions. Independent native PyTorch logits parity covers two GSM8K prompts. Both workflows used task-local CUDA runtimes. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `eval-url-gsm8k-qwen25-l2` | Qwen2.5-0.5B-Instruct, Two fixed public GSM8K prompts encoded with the Swift qwen2_5 template, BF16, Selected Swift ff512877 / 4.5.2; task-local Jittor core/compat, not repository default pins; independent native PyTorch 2.11 CUDA | Independent native PyTorch on the same token IDs, attention masks and weights; all logits and argmax positions exactly matched on both prompts under unchanged atol=rtol=0.01 | Bounded L2 for two selected inputs only; L3 does not apply to inference-only comparison; The GSM8K 100-request run supplies workflow evidence. Independent numerical parity covers two GSM8K prompts. The companion evidence page records the full official ARC workflow. |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `eval-url-gsm8k-qwen25-l2` | Task-local l2_official_qwen25_r105.py comparison via the actual Slurm shell runner; machine-specific full invocation retained outside this repository | Candidate, native reference and comparison exited 0; both prompts passed, zero failed or skipped; fallback 0. A separate official eval.sh run served all 100 GSM8K requests at 42.0% accuracy with zero server fallback; [batch summary](#adaptation-execution-eval-url-gsm8k-qwen25-l2) |

<a id="adaptation-execution-eval-url-gsm8k-qwen25-l2"></a>

### Selected adapted batch: eval-url-gsm8k-qwen25-l2

Actual selected result: Candidate, native reference and comparison exited 0; both prompts passed, zero failed or skipped; fallback 0. A separate official eval.sh run served all 100 GSM8K requests at 42.0% accuracy with zero server fallback. Bounded L2 for two selected inputs only; L3 does not apply to inference-only comparison.

Configuration: Qwen2.5-0.5B-Instruct; Two fixed public GSM8K prompts encoded with the Swift qwen2_5 template; BF16; Selected Swift ff512877 / 4.5.2; task-local Jittor core/compat, not repository default pins; independent native PyTorch 2.11 CUDA.

Reference and tolerance: Independent native PyTorch on the same token IDs, attention masks and weights; all logits and argmax positions exactly matched on both prompts under unchanged atol=rtol=0.01.

Actual tool / command boundary: Task-local l2_official_qwen25_r105.py comparison via the actual Slurm shell runner; machine-specific full invocation retained outside this repository.

Limit: The GSM8K 100-request run supplies workflow evidence. Independent numerical parity covers two GSM8K prompts. The companion evidence page records the full official ARC workflow..

[Bounded local evidence](cuda-evidence/eval-url-gsm8k-qwen25-l2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-eval-vlm"></a>

## Vision-language evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct BF16, single RTX 4090, vLLM PIECEWISE, RealWorldQA 100 | Verified · 1 configuration | [Selected CUDA evaluation evidence](cuda-evidence/realworldqa-vllm-piecewise-200504.md) | Official prediction and exact-match scoring completed at 68/100. A separate eager baseline reached 67/100. PIECEWISE used 280 Jittor CUDA Graph replays. Independent native parity covers one image. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#vlm-evaluation)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/eval/vlm/eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) | [Bounded result](cuda-evidence/realworldqa-vllm-piecewise-200504.md#vllm-piecewise) |
| [`examples/eval/vlm/eval.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm/eval.sh) | [Bounded result](cuda-evidence/realworldqa-vllm-eager-200113.md#vllm-eager) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-eval-vlm) |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## Multimodal DPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA, two RTX 4090 GPUs, ZeRO-2, RLAIF-V | Partially verified | [Official LoRA training evidence](cuda-evidence/multimodal-dpo-lora-205724-208492.md) | Official lora.sh completed 1,238 updates and final evaluation with a verified two-rank checkpoint and resume. The official four-GPU full.sh awaits validation. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/rlhf/dpo/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo/lora.sh) | [Bounded result](cuda-evidence/multimodal-dpo-lora-205724-208492.md) |
<a id="examples-train-multimodal-rlhf-gkd"></a>

## Multimodal GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-embedding"></a>

## Embedding-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-embedding) |

<a id="examples-train-reranker"></a>

## Reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

<a id="history-examples-train-reranker"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/train/reranker/train_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker.sh) | `iic/gte-reranker-modernbert-base` | ModernBERT training on SciDocs reranking data. |
| Ascend | [`examples/train/reranker/train_reranker.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker/train_reranker.sh) | `iic/gte-reranker-modernbert-base` | ModernBERT training on SciDocs reranking data. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-reranker) |

<a id="examples-train-seq-cls"></a>

## Classification and regression training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

<a id="history-examples-train-seq-cls"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/train/seq_cls/bert/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/sft.sh) | `AI-ModelScope/bert-base-chinese` | Chinese BERT classification fine-tuning and readback. |
| CPU | [`examples/train/seq_cls/regression/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/sft.sh) | `Qwen/Qwen2.5-0.5B` | Single-score regression on STS-B. |
| CPU | [`examples/train/seq_cls/qwen2_5/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/sft.sh) | `Qwen/Qwen2.5-0.5B` | JD review binary classification with LoRA. |
| Ascend | [`examples/train/seq_cls/bert/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/bert/sft.sh) | `AI-ModelScope/bert-base-chinese` | Chinese BERT classification fine-tuning and readback. |
| Ascend | [`examples/train/seq_cls/qwen2_5/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/qwen2_5/sft.sh) | `Qwen/Qwen2.5-0.5B` | JD review binary classification with LoRA. |
| Ascend | [`examples/train/seq_cls/regression/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls/regression/sft.sh) | `Qwen/Qwen2.5-0.5B` | Single-score regression on STS-B. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-seq-cls) |

<a id="examples-train-agent"></a>

## Agent fine-tuning and loss weighting

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-3B Hermes LoRA on one GPU and DeepSeek-R1-Distill-Qwen-1.5B ReAct ZeRO-2 on four GPUs, BF16, three updates each; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Partially verified | [Hermes LoRA CUDA evidence](cuda-evidence/agent-hermes-lora-cuda.md)<br>[Four-GPU ReAct validation](cuda-evidence/agent-react-four-cuda.md)<br>[ReAct GPU memory diagnostics](cuda-evidence/agent-react-cuda-diagnostic.md) | Hermes training and both LoRA inference modes passed. Four-GPU ReAct completed three updates, evaluation and saving with zero backend fallbacks. Qwen2.5 full and GLM-4 remain pending hardware. Full training, resume and matched per-batch trajectories are unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#agent-training)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/agent/deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/deepseek_r1.sh) | [Bounded result](cuda-evidence/agent-react-four-cuda.md) |
| [`examples/train/agent/loss_scale/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/train.sh) | [Bounded result](cuda-evidence/agent-hermes-lora-cuda.md) |
| [`examples/train/agent/loss_scale/infer_lora.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent/loss_scale/infer_lora.py) | [Bounded result](cuda-evidence/agent-hermes-lora-cuda.md#official-lora-inference-lora) |
<a id="examples-train-think-model"></a>

## Reasoning-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Single RTX 4090, original Qwen3-8B and DeepSeek-R1-0528-Qwen3-8B, BF16 LoRA, 2048 tokens | Verified · 3 configurations | [CUDA training evidence](cuda-evidence/think-model-cuda.md) | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/think_model/qwen3_demo1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo1.sh) | [Bounded result](cuda-evidence/think-model-cuda.md) |
| [`examples/train/think_model/qwen3_demo2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/qwen3_demo2.sh) | [Bounded result](cuda-evidence/think-model-cuda.md) |
| [`examples/train/think_model/deepseek_r1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model/deepseek_r1.sh) | [Bounded result](cuda-evidence/think-model-cuda.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-think-model) |

<a id="examples-train-cached-dataset"></a>

## Cached-dataset training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)


<a id="cuda-4090-examples-train-cached-dataset"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/cached_dataset/dpo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/dpo.sh) | Insufficient hardware | After caching, Megatron runs full DPO on Qwen3-VL-30B. The training and separate reference weights, FP32 gradient buffers, and remaining Adam states together exceed eight cards. |
| [`examples/train/cached_dataset/vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset/vlm.sh) | Insufficient hardware | The 28-layer [Omni text configuration](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/blob/main/config.json) plus two vocabulary matrices has about 7.6B parameters. At eight GPUs, replicated BF16 weights and sharded FP32 master weights/Adam moments already need about 24.8 GiB/rank before vision/audio weights or gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-cached-dataset) |

<a id="examples-train-early-stop"></a>

## Early-stopping training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-early-stop) |

<a id="examples-train-new-special-tokens"></a>

## Fine-tuning with new special tokens

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-new-special-tokens) |

<a id="examples-train-packing"></a>

## Sequence-packed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-packing) |

<a id="examples-train-padding-free"></a>

## Padding-free training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-padding-free) |

<a id="examples-train-predict-with-generate"></a>

## Generation-based training evaluation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-predict-with-generate) |

<a id="examples-train-rft"></a>

## Rejection-sampling fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-streaming"></a>

## Streaming-data training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-streaming) |

<a id="examples-deploy-agent"></a>

## Agent serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16, vLLM, Hermes, 8192-token context, one RTX 4090 | Verified · 1 configuration | [CUDA receipt](cuda-evidence/agent-deploy-214691.md) · [Reproduction](../tools/task_agent_deploy_cuda/run.sh) | Both HTTP response modes completed two-request tool round trips against independent native PyTorch. The Jittor CUDA worker recorded zero fallbacks on all four requests. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/deploy/agent/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/server.sh) | [Bounded result](cuda-evidence/agent-deploy-214691.md) |
| [`examples/deploy/agent/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent/client.py) | [Bounded result](cuda-evidence/agent-deploy-214691.md) |

The server and client entrypoints share one tested service configuration; they do not add two configuration passes.

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `agent-deploy-214691` | Qwen2.5-7B-Instruct, Official Beijing weather prompt, Hermes, 8192-token context, two requests per response mode, BF16 on one RTX 4090, Swift ff512877, Jittor and compat 2.0.2, jittor-vLLM 2.0.0.dev6, vLLM 0.29.0 | Independent PyTorch 2.11.0 and vLLM 0.21.0; identical tool and arguments, matching weather facts | The selected HTTP workflow and semantic comparison passed; training and resume do not apply to stateless inference; Limited to this single-GPU tool-call configuration; logits, concurrency, performance and default pins remain unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `agent-deploy-214691` | Pinned server.sh and the published structured tool round-trip client; native also executed the original client.py | Both processes exited zero; one Jittor CUDA worker processed all four candidate requests with zero fallbacks; [batch summary](#adaptation-execution-agent-deploy-214691) |

<a id="adaptation-execution-agent-deploy-214691"></a>

### Selected adapted batch: agent-deploy-214691

Actual selected result: Both processes exited zero; one Jittor CUDA worker processed all four candidate requests with zero fallbacks. The selected HTTP workflow and semantic comparison passed; training and resume do not apply to stateless inference.

Configuration: Qwen2.5-7B-Instruct; Official Beijing weather prompt, Hermes, 8192-token context, two requests per response mode; BF16 on one RTX 4090; Swift ff512877, Jittor and compat 2.0.2, jittor-vLLM 2.0.0.dev6, vLLM 0.29.0.

Reference and tolerance: Independent PyTorch 2.11.0 and vLLM 0.21.0; identical tool and arguments, matching weather facts.

Actual tool / command boundary: Pinned server.sh and the published structured tool round-trip client; native also executed the original client.py.

Limit: Limited to this single-GPU tool-call configuration; logits, concurrency, performance and default pins remain unverified.

[Bounded local evidence](cuda-evidence/agent-deploy-214691.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-deploy-bert"></a>

## BERT serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

<a id="history-examples-deploy-bert"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | `AI-ModelScope/bert-base-chinese` | BERT HTTP server and client request. |
| Ascend | [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | `AI-ModelScope/bert-base-chinese` | BERT HTTP server and client request. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Local BERT classifier and adapter, BF16; tested Swift 4.5.2 with task-local Jittor/compat 2.0.2 | Verified · 1 configuration | [Bounded local evidence](cuda-evidence/bert-deploy-local.md) | The fixed linked server.sh and client.py workflow is complete for this one tested CUDA configuration: L1/L4 service and client, plus independent same-asset CUDA L2 logits; L3 does not apply. The task-local runtime does not certify the repository default Jittor/compat pins. Other assets, inputs and earlier failures remain outside this result. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/deploy/bert/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/server.sh) | [Bounded result](cuda-evidence/bert-deploy-local.md) |
| [`examples/deploy/bert/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert/client.py) | [Bounded result](cuda-evidence/bert-deploy-local.md) |

The server and client entrypoints share one tested service configuration; they do not add two configuration passes.

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `bert-deploy-local` | Local Chinese BERT classifier and swift/test_bert adapter, Two public Chinese texts through the original Swift BERT service and a separate InferClient process, BF16, Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2; repository default installed stack not implied | Independent native Torch 2.11 CUDA logits comparison reused the same model, adapter, tokenizer, BF16 and two texts: matching tokens, masks and labels; max absolute difference 0.01416786 under the original atol 0.08 and rtol 0.02. The service HTTP endpoint returns labels only | Bounded L1/L2/L4 for this configuration; L2 comes from a separate same-asset inference run, not HTTP logits; L3 not applicable to a stateless service; The fixed linked server.sh and client.py workflow is complete at this selected configuration under applicable L1/L2/L4; two earlier failures remain recorded. Other models, inputs, precisions, engines and the repository default Jittor/compat pins are unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `bert-deploy-local` | Original server.sh and client.py; task-local test_public_bert_deploy_cuda.py::test_public_bert_cli_http; full machine-specific command retained privately | Selected one-GPU CUDA regression: JUnit 1 passed, 0 failed, 0 skipped; exit 0; fallback 0; [batch summary](#adaptation-execution-bert-deploy-local) |

<a id="adaptation-execution-bert-deploy-local"></a>

### Selected adapted batch: bert-deploy-local

Actual selected result: Selected one-GPU CUDA regression: JUnit 1 passed, 0 failed, 0 skipped; exit 0; fallback 0. Bounded L1/L2/L4 for this configuration; L2 comes from a separate same-asset inference run, not HTTP logits; L3 not applicable to a stateless service.

Configuration: Local Chinese BERT classifier and swift/test_bert adapter; Two public Chinese texts through the original Swift BERT service and a separate InferClient process; BF16; Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2; repository default installed stack not implied.

Reference and tolerance: Independent native Torch 2.11 CUDA logits comparison reused the same model, adapter, tokenizer, BF16 and two texts: matching tokens, masks and labels; max absolute difference 0.01416786 under the original atol 0.08 and rtol 0.02. The service HTTP endpoint returns labels only.

Actual tool / command boundary: Original server.sh and client.py; task-local test_public_bert_deploy_cuda.py::test_public_bert_cli_http; full machine-specific command retained privately.

Limit: The fixed linked server.sh and client.py workflow is complete at this selected configuration under applicable L1/L2/L4; two earlier failures remain recorded. Other models, inputs, precisions, engines and the repository default Jittor/compat pins are unverified.

[Bounded local evidence](cuda-evidence/bert-deploy-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-deploy-embedding"></a>

## Embedding serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

<a id="history-examples-deploy-embedding"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/deploy/embedding/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `Qwen/Qwen3-Embedding-0.6B` | Embedding service and client request. |
| Ascend | [`examples/deploy/embedding/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | `Qwen/Qwen3-Embedding-0.6B` | Embedding service and client request. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen3-Embedding-0.6B BF16, one RTX 4090, SGLang and vLLM eager | Verified · 2 configurations | [Official CUDA embedding evidence](cuda-evidence/qwen3-embedding-service-214851-214945.md)<br>[Earlier local evidence](cuda-evidence/embedding-service-local.md) | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


| Official entrypoint | Default model / backend | NVIDIA CUDA result |
|---|---|---|
| [`server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/server.sh) | Qwen/Qwen3-Embedding-0.6B / SGLang | [Verified](cuda-evidence/qwen3-embedding-service-214851-214945.md) |
| [`client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding/client.py) | Qwen/Qwen3-Embedding-0.6B / vLLM | [Verified](cuda-evidence/qwen3-embedding-service-214851-214945.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen3-Embedding-0.6B BF16, Qwen3-Embedding-0.6B BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-embedding) |

<a id="examples-deploy-reranker"></a>

## Reranker serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

<a id="history-examples-deploy-reranker"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | `BAAI/bge-reranker-v2-m3` | Reranking service and client request. |
| Ascend | [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | `BAAI/bge-reranker-v2-m3` | Reranking service and client request. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Original BGE FP32 and Qwen3-Reranker-0.6B BF16, Torch/vLLM CUDA, three original entrypoints; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 2 configurations | [Original service entrypoint evidence](cuda-evidence/reranker-service-original-local.md) | All three fixed-link official entrypoints passed in two selected CUDA configurations with independent native score comparisons. The necessary Swift patch was tested locally but its personal remote delivery is unverified; Jittor core and integrated default pins are not certified. Earlier failures remain; public performance was not measured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/deploy/reranker/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/server.sh) | [Bounded result](cuda-evidence/reranker-service-original-local.md#server-sh) |
| [`examples/deploy/reranker/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client.py) | [Bounded result](cuda-evidence/reranker-service-original-local.md#client-py) |
| [`examples/deploy/reranker/client_generative.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker/client_generative.py) | [Bounded result](cuda-evidence/reranker-service-original-local.md#client-generative-py) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | BAAI/bge-reranker-v2-m3 FP32, Qwen3-Reranker-0.6B BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reranker) |

<a id="examples-deploy-reward-model"></a>

## Reward-model serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

<a id="history-examples-deploy-reward-model"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/deploy/reward_model/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model/server.sh) | `Shanghai_AI_Laboratory/internlm2-1_8b-reward` | Reward-model service and client request. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | InternLM2 reward; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | InternLM2 reward; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-deploy-reward-model) |

<a id="examples-deploy-seq-cls"></a>

## Sequence-classification serving

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

<a id="history-examples-deploy-seq-cls"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | `Qwen/Qwen2.5-0.5B` | Each backend served its own classification adapter and handled client requests. |
| Ascend | [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | `Qwen/Qwen2.5-0.5B` | Each backend served its own classification adapter and handled client requests. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Local Qwen2 sequence-classification checkpoint, FP32, fixed Swift ff512877; task-local Jittor adapter revision | Verified · 1 configuration | [Current fixed-link evidence](cuda-evidence/seq-cls-official-qwen2-local.md)<br>[Separate adapted batch: seq-cls-http-qwen2](#adaptation-execution-seq-cls-http-qwen2)<br>[Separate adapted batch: seq-cls-official-qwen2](#adaptation-execution-seq-cls-official-qwen2) | Both linked server.sh and client.py entrypoints passed for the same local FP32 checkpoint and fixed messages: L1, independent native Torch LAST-position L2, and workflow L4; inference L3 does not apply. The adapter selects Triton attention and NO_COMPILATION only when defaults are implicit. Earlier unadapted and different-pooling failures remain; other checkpoints, pooling semantics and default integrated runtime are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/deploy/seq_cls/server.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/server.sh) | [Bounded result](cuda-evidence/seq-cls-official-qwen2-local.md) |
| [`examples/deploy/seq_cls/client.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls/client.py) | [Bounded result](cuda-evidence/seq-cls-official-qwen2-local.md) |

The server and client entrypoints share one tested service configuration; they do not add two configuration passes.

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `seq-cls-http-qwen2` | local Qwen2 sequence classifier, Local checkpoint-8, two labels, maximum length 64, eight sequential HTTP requests, FP32, Public example source 88d72795; tested Swift 4.6.0.dev0; earlier than current pins | Eight HTTP predictions matched direct inference through the same Swift TransformersEngine and checkpoint; independent native PyTorch L2 is pending | Bounded L1/L4 pass; L2 not established; L3 not applicable to inference; Current default pins, original recipe, external ingress, vLLM, other models and classification accuracy are unverified |
| `seq-cls-official-qwen2` | Local Qwen2 sequence-classification checkpoint with two labels, The fixed public server.sh and client.py entrypoints, each with the original messages and only the checkpoint placeholder resolved, FP32 CUDA, Pinned official Swift ff512877; task-local Jittor adapter revision aebf8f4 on the personal source branch; vLLM V1 | Independent native PyTorch CUDA on the same checkpoint and actual token IDs, using the vLLM LAST pooling position: both entrypoints have maximum absolute logit difference 0.0218987 <= 0.05, relative L2 0.00425415 <= 0.02, and the same label 1 | Fixed linked workflow: L1, independent numerical L2, and legacy workflow L4 passed; inference L3 not applicable; public performance not measured; Only this checkpoint, FP32, messages and task-local runtime. Earlier unadapted FlexAttention/FX failure and mismatched default non-PAD pooling comparison remain failures; other checkpoints, explicit backend choices and repository default integrated runtime are unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `seq-cls-http-qwen2` | Public swift deploy health, model-list and chat-completions HTTP endpoints; task-local pytest; complete machine-specific command retained privately | Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; fallback 0; earlier failure retained; [batch summary](#adaptation-execution-seq-cls-http-qwen2) |
| `seq-cls-official-qwen2` | Original swift deploy server.sh and original client.py run_deploy entrypoints; only the checkpoint placeholder resolves to a local model directory; machine-specific orchestration is retained privately | Both fixed linked entrypoints exited 0 on one CUDA GPU; 2 passed, 0 failed, 0 skipped; fallback stayed 0; [batch summary](#adaptation-execution-seq-cls-official-qwen2) |

<a id="adaptation-execution-seq-cls-http-qwen2"></a>

### Selected adapted batch: seq-cls-http-qwen2

Actual selected result: Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; fallback 0; earlier failure retained. Bounded L1/L4 pass; L2 not established; L3 not applicable to inference.

Configuration: local Qwen2 sequence classifier; Local checkpoint-8, two labels, maximum length 64, eight sequential HTTP requests; FP32; Public example source 88d72795; tested Swift 4.6.0.dev0; earlier than current pins.

Reference and tolerance: Eight HTTP predictions matched direct inference through the same Swift TransformersEngine and checkpoint; independent native PyTorch L2 is pending.

Actual tool / command boundary: Public swift deploy health, model-list and chat-completions HTTP endpoints; task-local pytest; complete machine-specific command retained privately.

Limit: Current default pins, original recipe, external ingress, vLLM, other models and classification accuracy are unverified.

[Bounded local evidence](cuda-evidence/seq-cls-http-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-seq-cls-official-qwen2"></a>

### Selected adapted batch: seq-cls-official-qwen2

Actual selected result: Both fixed linked entrypoints exited 0 on one CUDA GPU; 2 passed, 0 failed, 0 skipped; fallback stayed 0. Fixed linked workflow: L1, independent numerical L2, and legacy workflow L4 passed; inference L3 not applicable; public performance not measured.

Configuration: Local Qwen2 sequence-classification checkpoint with two labels; The fixed public server.sh and client.py entrypoints, each with the original messages and only the checkpoint placeholder resolved; FP32 CUDA; Pinned official Swift ff512877; task-local Jittor adapter revision aebf8f4 on the personal source branch; vLLM V1.

Reference and tolerance: Independent native PyTorch CUDA on the same checkpoint and actual token IDs, using the vLLM LAST pooling position: both entrypoints have maximum absolute logit difference 0.0218987 <= 0.05, relative L2 0.00425415 <= 0.02, and the same label 1.

Actual tool / command boundary: Original swift deploy server.sh and original client.py run_deploy entrypoints; only the checkpoint placeholder resolves to a local model directory; machine-specific orchestration is retained privately.

Limit: Only this checkpoint, FP32, messages and task-local runtime. Earlier unadapted FlexAttention/FX failure and mismatched default non-PAD pooling comparison remain failures; other checkpoints, explicit backend choices and repository default integrated runtime are unverified.

[Bounded local evidence](cuda-evidence/seq-cls-official-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)


<a id="cuda-4090-examples-train-flash-attention-3"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/flash_attention_3/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3/transformers.sh) | Insufficient hardware | The command explicitly selects FlashAttention 3, which requires Hopper. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-liger"></a>

## Liger-accelerated training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-liger) |

<a id="examples-train-moe"></a>

## MoE model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

<a id="history-examples-train-moe"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/moe/qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/qwen3_moe.sh) | `Qwen/Qwen3-30B-A3B-Instruct-2507` | BF16 LoRA training, validation and fresh-process readback for the MoE model. |

### Device validation


<a id="cuda-4090-examples-train-moe"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/moe/llama4.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe/llama4.sh) | Insufficient hardware | Llama 4 Scout BF16 LoRA with ZeRO-3 and no parameter offload. About 109B total parameters require about 203 GiB for the weights alone, above the total memory of eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-moe) |

<a id="examples-train-plugins-loss-scale-sh"></a>

## Custom loss scale training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/loss_scale.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [CUDA acceptance evidence](cuda-evidence/loss-scale-205134-205214.md) | The original training recipe, independent PyTorch comparison, and fresh-process resume passed on one RTX 4090 with the task-local source patches. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/plugins/loss_scale.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/loss_scale.sh) | [Bounded result](cuda-evidence/loss-scale-205134-205214.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `loss-scale-cuda` | Qwen2.5-7B-Instruct, swift/self-cognition#1000, LoRA rank 8 and 16 microbatches per update, BF16 on one RTX 4090, Swift ff512877, Jittor cb4804ae with the task patch | Independent PyTorch with frozen tolerances for 16 losses, 392 gradients and 392 updates | Training, numerical and resume gates passed with timing and peak memory recorded; Scope covers the selected single-GPU configuration |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `loss-scale-cuda` | Pinned loss_scale.sh and fresh-process resume | All 63 steps completed with zero CUDA fallbacks; [batch summary](#adaptation-execution-loss-scale-cuda) |

<a id="adaptation-execution-loss-scale-cuda"></a>

### Selected adapted batch: loss-scale-cuda

Actual selected result: All 63 steps completed with zero CUDA fallbacks. Training, numerical and resume gates passed with timing and peak memory recorded.

Configuration: Qwen2.5-7B-Instruct; swift/self-cognition#1000, LoRA rank 8 and 16 microbatches per update; BF16 on one RTX 4090; Swift ff512877, Jittor cb4804ae with the task patch.

Reference and tolerance: Independent PyTorch with frozen tolerances for 16 losses, 392 gradients and 392 updates.

Actual tool / command boundary: Pinned loss_scale.sh and fresh-process resume.

Limit: Scope covers the selected single-GPU configuration.

[Bounded local evidence](cuda-evidence/loss-scale-205134-205214.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-plugins-tuner-phi4-mm-sh"></a>

## Phi-4 multimodal custom tuner training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Phi-4-multimodal-instruct BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [CUDA acceptance evidence](cuda-evidence/phi4-tuner-cuda13.md) | The original training recipe, independent PyTorch comparison, and fresh-process resume passed on one RTX 4090 with the task-local source patches. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#phi4-plugins)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/plugins/tuner_phi4_mm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh) | [Bounded result](cuda-evidence/phi4-tuner-cuda13.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `phi4-tuner-cuda` | Phi-4-multimodal-instruct, Official handwritten LaTeX OCR, DummyTuner, 16 microbatches per update, four workers, BF16 on one RTX 4090, Swift ff512877, Jittor 01d73a11 with the task patch, CUDA 13 | Independent PyTorch with frozen tolerances for 32 gradients, 32 AdamW updates and final evaluation | Training, numerical and resume gates passed with timing and peak memory recorded; Scope covers the selected single-GPU configuration |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `phi4-tuner-cuda` | Pinned tuner_phi4_mm.sh continued from checkpoint 200 | Step 1249 completed with zero CUDA fallbacks; [batch summary](#adaptation-execution-phi4-tuner-cuda) |

<a id="adaptation-execution-phi4-tuner-cuda"></a>

### Selected adapted batch: phi4-tuner-cuda

Actual selected result: Step 1249 completed with zero CUDA fallbacks. Training, numerical and resume gates passed with timing and peak memory recorded.

Configuration: Phi-4-multimodal-instruct; Official handwritten LaTeX OCR, DummyTuner, 16 microbatches per update, four workers; BF16 on one RTX 4090; Swift ff512877, Jittor 01d73a11 with the task patch, CUDA 13.

Reference and tolerance: Independent PyTorch with frozen tolerances for 32 gradients, 32 AdamW updates and final evaluation.

Actual tool / command boundary: Pinned tuner_phi4_mm.sh continued from checkpoint 200.

Limit: Scope covers the selected single-GPU configuration.

[Bounded local evidence](cuda-evidence/phi4-tuner-cuda13.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-sampler-distill"></a>

## Distillation data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Local Qwen2 ~0.5B FP32 teacher, eight arithmetic rows, MathORM/client, public Swift sampling API | Partially verified | [Bounded local evidence](cuda-evidence/sampler-distill-qwen2-local.md) | Only adapted single-GPU L1/L4 are bounded; independent L2 is absent and L3 does not apply to read-only sampling. Original Ray/cloud/PRM recipe and current default installed stack remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `sampler-distill-qwen2-local` | local Qwen2 approximately 0.5B causal language model, Eight local arithmetic rows, two candidates each; local teacher service, MathORM, client engine, no Ray, Teacher service FP32; effective sampling-side precision pending public evidence, Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default installed stack not implied | Eight output rows with generation and ORM events per row; no independent PyTorch numerical reference or answer-quality check | Bounded L1/L4 for the public Swift sampling API; L2 not established; L3 not applicable to read-only sampling; Original four-GPU Ray/cloud, remote competition_math, PRM and math answer quality untested; original full example and upstream tests not executed; no full formal-task pass increment |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `sampler-distill-qwen2-local` | Task-local pytest called public Swift SamplingArguments/sampling_main/DistillSampler and launched a local swift deploy teacher; full original machine-specific command retained privately | Selected one-GPU regression JUnit 1 passed, 0 failed, 0 skipped, process exit 0, fallback 0; [batch summary](#adaptation-execution-sampler-distill-qwen2-local) |

<a id="adaptation-execution-sampler-distill-qwen2-local"></a>

### Selected adapted batch: sampler-distill-qwen2-local

Actual selected result: Selected one-GPU regression JUnit 1 passed, 0 failed, 0 skipped, process exit 0, fallback 0. Bounded L1/L4 for the public Swift sampling API; L2 not established; L3 not applicable to read-only sampling.

Configuration: local Qwen2 approximately 0.5B causal language model; Eight local arithmetic rows, two candidates each; local teacher service, MathORM, client engine, no Ray; Teacher service FP32; effective sampling-side precision pending public evidence; Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 runtime; current default installed stack not implied.

Reference and tolerance: Eight output rows with generation and ORM events per row; no independent PyTorch numerical reference or answer-quality check.

Actual tool / command boundary: Task-local pytest called public Swift SamplingArguments/sampling_main/DistillSampler and launched a local swift deploy teacher; full original machine-specific command retained privately.

Limit: Original four-GPU Ray/cloud, remote competition_math, PRM and math answer quality untested; original full example and upstream tests not executed; no full formal-task pass increment.

[Bounded local evidence](cuda-evidence/sampler-distill-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-sampler-sample"></a>

## Model-generated data sampling

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-3B-Instruct, original Math ORM and Qwen2.5-Math-PRM-7B, four RTX 4090 GPUs | Verified · 1 configuration | [Official sampling comparison](cuda-evidence/sampler-sample-official-231143.en.md) | PyTorch and Jittor completed the official sampling workflow. Jittor verified all 64 candidates and both reward stages. Numerical parity was not assessed. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `sampler-sample-qwen2` | Qwen2-0.5B, Two local prompts, two samples each, four JSONL rows; Transformers sampler, FP32, Official example index ff512877; tested Swift 4.5.2; downstream source alignment with current pins pending | Original user text and output structure assertions; no independent native PyTorch numerical reference or generation quality check | Bounded L1 pass; L2 not established; L3 not applicable to inference; original public CLI L4 not established; Original four-rank vLLM, Qwen2.5-VL-3B, remote data, PRM/ORM and semantic quality are untested; no full-task formal-pass increment |
| `sampler-sample-official-231143` | Qwen2.5-VL-3B-Instruct / Qwen2.5-Math-PRM-7B, 16 competition_math questions, four candidates each, 2048 input tokens and 768 generated tokens, original Math ORM and PRM, PRM BF16, Swift ff512877; four RTX 4090 GPUs; independent PyTorch and Jittor runtimes | The independent PyTorch run kept 22 preference records. Checks cover candidate and scoring counts and output structure | Official generation, scoring, and output stages passed. The main process recorded zero fallback. Training is inapplicable; Same official models and dataset. Stochastic outputs and runtime version differences are recorded. Per-item numerical parity is unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `sampler-sample-qwen2` | Task-local pytest directly invoked SwiftSampling.main to VanillaSampler to TransformersEngine; not the original public shell/CLI; complete machine-specific command retained privately | Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; four JSONL rows; fallback 0; [batch summary](#adaptation-execution-sampler-sample-qwen2) |
| `sampler-sample-official-231143` | Official examples/sampler/sample/sample.sh, with task-local cache and vLLM compatibility code | PyTorch and Jittor exited zero. Jittor generated 64 candidates, called each scorer 16 times, and kept 23 preference records; [batch summary](#adaptation-execution-sampler-sample-official-231143) |

<a id="adaptation-execution-sampler-sample-qwen2"></a>

### Selected adapted batch: sampler-sample-qwen2

Actual selected result: Selected configuration: 1 passed, 0 failed, 0 skipped, exit 0; four JSONL rows; fallback 0. Bounded L1 pass; L2 not established; L3 not applicable to inference; original public CLI L4 not established.

Configuration: Qwen2-0.5B; Two local prompts, two samples each, four JSONL rows; Transformers sampler; FP32; Official example index ff512877; tested Swift 4.5.2; downstream source alignment with current pins pending.

Reference and tolerance: Original user text and output structure assertions; no independent native PyTorch numerical reference or generation quality check.

Actual tool / command boundary: Task-local pytest directly invoked SwiftSampling.main to VanillaSampler to TransformersEngine; not the original public shell/CLI; complete machine-specific command retained privately.

Limit: Original four-rank vLLM, Qwen2.5-VL-3B, remote data, PRM/ORM and semantic quality are untested; no full-task formal-pass increment.

[Bounded local evidence](cuda-evidence/sampler-sample-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-sampler-sample-official-231143"></a>

### Selected adapted batch: sampler-sample-official-231143

Actual selected result: PyTorch and Jittor exited zero. Jittor generated 64 candidates, called each scorer 16 times, and kept 23 preference records. Official generation, scoring, and output stages passed. The main process recorded zero fallback. Training is inapplicable.

Configuration: Qwen2.5-VL-3B-Instruct / Qwen2.5-Math-PRM-7B; 16 competition_math questions, four candidates each, 2048 input tokens and 768 generated tokens, original Math ORM and PRM; PRM BF16; Swift ff512877; four RTX 4090 GPUs; independent PyTorch and Jittor runtimes.

Reference and tolerance: The independent PyTorch run kept 22 preference records. Checks cover candidate and scoring counts and output structure.

Actual tool / command boundary: Official examples/sampler/sample/sample.sh, with task-local cache and vLLM compatibility code.

Limit: Same official models and dataset. Stochastic outputs and runtime version differences are recorded. Per-item numerical parity is unverified.

[Bounded local evidence](cuda-evidence/sampler-sample-official-231143.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-custom"></a>

## Custom models, datasets and templates

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Official dataset.py, model.py and model_hf.py | Selected original CPU case passed | [CPU dataset evidence](cuda-evidence/custom-dataset-cpu.md)<br>[CPU custom model evidence](cuda-evidence/custom-nemotron-cpu.en.md) | CPU verification covers three linked entrypoints. Both model entrypoints passed the original Swift/Jinja assertion. |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Partially verified | [Bounded CUDA evidence](cuda-evidence/custom-qwen2-local.md)<br>[Original CPU dataset evidence](cuda-evidence/custom-dataset-cpu.md) | A substitute Qwen2 training configuration passed L1–L4. Original CPU results are listed in the CPU row. Later SmolLM2 regressions failed and remain open. No full-row pass. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `custom-qwen2-bounded` | Qwen2-0.5B local substitute, Task-local custom model, dataset and template; three training updates, checkpoint reload and two resumed updates, FP32, Swift ff512877 / 4.5.2; task-local runtime, not repository default pins | Independent native comparison with matched dropout: loss and logits under 0.005, two gradients under 0.02; observed scaled errors at most 3.03e-6 | Substitute configuration L1/L2/L3/L4 passed; not an original official recipe; Original dataset.py passed separately on CPU; seven other official cases remain unverified. Earlier and later failures retained |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `custom-qwen2-bounded` | Public Swift sft CLI via a task-local runner; strict test_public_custom_cuda.py::test_custom_public_cli_checkpoint_cuda; machine-specific command private | One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; fresh-process reload passed; [batch summary](#adaptation-execution-custom-qwen2-bounded) |

<a id="adaptation-execution-custom-qwen2-bounded"></a>

### Selected adapted batch: custom-qwen2-bounded

Actual selected result: One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; fresh-process reload passed. Substitute configuration L1/L2/L3/L4 passed; not an original official recipe.

Configuration: Qwen2-0.5B local substitute; Task-local custom model, dataset and template; three training updates, checkpoint reload and two resumed updates; FP32; Swift ff512877 / 4.5.2; task-local runtime, not repository default pins.

Reference and tolerance: Independent native comparison with matched dropout: loss and logits under 0.005, two gradients under 0.02; observed scaled errors at most 3.03e-6.

Actual tool / command boundary: Public Swift sft CLI via a task-local runner; strict test_public_custom_cuda.py::test_custom_public_cli_checkpoint_cuda; machine-specific command private.

Limit: Original dataset.py passed separately on CPU; seven other official cases remain unverified. Earlier and later failures retained.

[Bounded local evidence](cuda-evidence/custom-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-ascend-activation-cpu-offload"></a>

## Activation CPU-offloaded training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Dual RTX 4090, original Qwen3-8B, BF16 LoRA, FSDP2, 4096-token limit | Verified · 1 configuration | [CUDA validation evidence](cuda-evidence/activation-cpu-offload-qwen3-8b.en.md) | Two optimizer steps passed with the same batches as native PyTorch, sharded model and optimizer readback, and fresh-process resume. Evidence covers the selected two-step configuration with its task-local runtime. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `activation-offload-qwen3-8b` | Qwen3-8B, Original Chinese Alpaca data, 32 microbatches per rank, maximum length 4096, Dual RTX 4090, BF16 LoRA rank 8, FSDP2, Swift ff512877 and task-local Jittor f9f543e78 | Independent PyTorch CUDA with identical input fingerprints. The two loss differences were 0.105% and 0.018%, within the 1% tolerance | Functional, numerical, training, and resume checks passed for the selected dual-GPU configuration; Scope covers two steps on the task-local runtime. Full-epoch training and performance acceptance are outside this evidence |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `activation-offload-qwen3-8b` | Pinned train.sh through the task runner, with sharded checkpoint readback and fresh-process resume | Two optimizer steps, exact model and optimizer shard readback, and fresh-process resume passed with zero backend fallback on both ranks; [batch summary](#adaptation-execution-activation-offload-qwen3-8b) |

<a id="adaptation-execution-activation-offload-qwen3-8b"></a>

### Selected adapted batch: activation-offload-qwen3-8b

Actual selected result: Two optimizer steps, exact model and optimizer shard readback, and fresh-process resume passed with zero backend fallback on both ranks. Functional, numerical, training, and resume checks passed for the selected dual-GPU configuration.

Configuration: Qwen3-8B; Original Chinese Alpaca data, 32 microbatches per rank, maximum length 4096; Dual RTX 4090, BF16 LoRA rank 8, FSDP2; Swift ff512877 and task-local Jittor f9f543e78.

Reference and tolerance: Independent PyTorch CUDA with identical input fingerprints. The two loss differences were 0.105% and 0.018%, within the 1% tolerance.

Actual tool / command boundary: Pinned train.sh through the task runner, with sharded checkpoint readback and fresh-process resume.

Limit: Scope covers two steps on the task-local runtime. Full-epoch training and performance acceptance are outside this evidence.

[Bounded local evidence](cuda-evidence/activation-cpu-offload-qwen3-8b.en.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-export-ollama-sh"></a>

## Ollama model export

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Original ollama.sh with Qwen/Qwen2.5-1.5B-Instruct, automatic model and template selection | Linked export case passed on CPU | [Original CPU export evidence](cuda-evidence/ollama-cpu-modelfile-local.md) | The sole linked export entrypoint produced a byte-identical Modelfile against independent native Torch; program GPUs: 0. CUDA is unverified; Ollama create/run and GGUF conversion are separate workflows. |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


The unchanged script produced identical 489-byte Modelfiles with native PyTorch and the patched Jittor runtime. The older 516-byte comparison used a different local path and explicit model and template flags. Both runs cover CPU/meta export only. See the evidence for the exact runtime and file hashes.

<a id="examples-export-push-to-hub-sh"></a>

## Publishing models to the Hub

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-infer-demo-agent-py"></a>

## Agent inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B-Instruct BF16, TransformersEngine, one RTX 4090 | Verified · 1 configuration | [Agent inference CUDA evidence](cuda-evidence/agent-demo-bf16-parity.en.md) | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_agent.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py) | [Verified](cuda-evidence/agent-demo-bf16-parity.en.md#infer) |
| `infer_stream` (`demo_agent.py`) | [Verified](cuda-evidence/agent-demo-bf16-parity.en.md#infer-stream) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `agent-demo-qwen25-direct` | Local Qwen2.5-1.5B-Instruct substitute, Fixed Beijing weather-tool request and response; infer and infer_stream functions, FP32, Official Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 and core 507742d | Tool name, arguments and local response asserted; independent native numerical logits absent; L2 open | L1/L4 bounded pass; L2 pending; L3 not applicable to inference-only function; Original larger model, HTTP deployment, live tools and other locations unverified; earlier L2 gap retained |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `agent-demo-qwen25-direct` | Pinned demo_agent.py direct functions via task-local test_agent_demo_local.py::test_agent_weather_tool_both_modes; full machine command private | One selected CUDA test passed, zero failed or skipped, exit 0, fallback 0; four tool interactions; [batch summary](#adaptation-execution-agent-demo-qwen25-direct) |

<a id="adaptation-execution-agent-demo-qwen25-direct"></a>

### Selected adapted batch: agent-demo-qwen25-direct

Actual selected result: One selected CUDA test passed, zero failed or skipped, exit 0, fallback 0; four tool interactions. L1/L4 bounded pass; L2 pending; L3 not applicable to inference-only function.

Configuration: Local Qwen2.5-1.5B-Instruct substitute; Fixed Beijing weather-tool request and response; infer and infer_stream functions; FP32; Official Swift ff512877 / 4.5.2; task-local Jittor/compat 2.0.2 and core 507742d.

Reference and tolerance: Tool name, arguments and local response asserted; independent native numerical logits absent; L2 open.

Actual tool / command boundary: Pinned demo_agent.py direct functions via task-local test_agent_demo_local.py::test_agent_weather_tool_both_modes; full machine command private.

Limit: Original larger model, HTTP deployment, live tools and other locations unverified; earlier L2 gap retained.

[Bounded local evidence](cuda-evidence/agent-demo-qwen25-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-demo-bert-py"></a>

## BERT classification inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

<a id="history-examples-infer-demo-bert-py"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| CPU | [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | `AI-ModelScope/bert-base-chinese` | Chinese classification demo and CLI inference. |
| Ascend | [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | `AI-ModelScope/bert-base-chinese` | Chinese classification demo and CLI inference. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | Official BERT LoRA demo, 1,000 JD examples and two public strings | Selected CPU case passed | [CPU evidence](cuda-evidence/bert-infer-login-cpu.en.md) | Linux login node, zero GPUs. Numeric comparison covers two public inputs. |
| NVIDIA / CUDA | BERT classification, DAMO_NLP/jd:cls#1000, seed 42 and two public strings. The [88d script](https://github.com/modelscope/ms-swift/blob/88d727951203256baa564c643c651b6f8d90fd7e/examples/infer/demo_bert.py) matches the ff512 script byte for byte. Swift 4.5.2 ran at ff512. | Verified · 1 configuration | [BERT r14 fixed-configuration evidence](https://github.com/JittorEcosystem/jittor-ms-swift/blob/0f4aa2ae82052a21ab981ef082721e28be71869c/docs/validation.md#examples-infer-demo-bert-py) | L1/L2 for r14 with logits checked on two public inputs. L3 inapplicable. The historical L4 workflow record grants no speed claim. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_bert.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py) | [Verified](cuda-evidence/bert-infer-r14.md) |
<a id="examples-infer-demo-embedding-py"></a>

## Embedding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen3-VL-Embedding-2B BF16, Qwen3-Embedding-4B FP16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 2 configurations | [Original CUDA embedding evidence](cuda-evidence/qwen3-demo-embedding-cuda.md)<br>[Separate adapted batch: qwen3-demo-embedding-vl](#adaptation-execution-qwen3-demo-embedding-vl)<br>[Separate adapted batch: qwen3-demo-embedding-text](#adaptation-execution-qwen3-demo-embedding-text)<br>[Separate adapted batch: embedding-infer-qwen2-text](#adaptation-execution-embedding-infer-qwen2-text) | Both original branches passed on one RTX 4090 each with FlashAttention 2 and independent CUDA PyTorch vector and score comparisons. The result covers the recorded task-local runtime. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_embedding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py) | [Bounded result](cuda-evidence/qwen3-demo-embedding-cuda.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `qwen3-demo-embedding-vl` | Qwen3-VL-Embedding-2B, Original text and text-with-JPEG requests, two 2048-dimensional embeddings, BF16, FlashAttention 2, one RTX 4090, Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13 | Independent native PyTorch CUDA, cosine 0.999321, max abs 0.003174, score abs 0.008539 | L1, L2 and L4 passed. L3 is inapplicable to stateless inference; Scope covers the recorded original inputs, model, precision and task-local runtime |
| `qwen3-demo-embedding-text` | Qwen3-Embedding-4B, Original capital-of-China query and passage, two 2560-dimensional embeddings, FP16, FlashAttention 2, one RTX 4090, Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13 | Independent native PyTorch CUDA, cosine 0.999997, max abs 0.000427, score abs 0.000600 | L1, L2 and L4 passed. L3 is inapplicable to stateless inference; Scope covers the recorded original inputs, model, precision and task-local runtime |
| `embedding-infer-qwen2-text` | Qwen2-0.5B local embedding checkpoint substituted for original Qwen3-Embedding-4B, Two fixed public text inputs through run_qwen3_emb; two finite 896-dimensional embeddings, FP32 eager; original example FP16 and flash_attention_2, Public demo file matches ff512877, but tested installed Swift source is earlier 88d72795; task-local runtime | Fresh-engine and direct same-Swift-TransformersEngine comparisons had zero difference at rtol 1e-5, atol 1e-6; independent native PyTorch L2 absent | L1/L4 bounded pass; independent L2 pending; L3 not applicable to inference-only function; The historical batch covers the substituted local checkpoint and same-engine consistency |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `qwen3-demo-embedding-vl` | Pinned demo_embedding.py entry run_qwen3_vl_emb. Execution details in the linked evidence | Single-GPU CUDA exited zero with the vector and original dot-product assertions passed; [batch summary](#adaptation-execution-qwen3-demo-embedding-vl) |
| `qwen3-demo-embedding-text` | Pinned demo_embedding.py entry run_qwen3_emb. Execution details in the linked evidence | Single-GPU CUDA exited zero with the vector and original dot-product assertions passed; [batch summary](#adaptation-execution-qwen3-demo-embedding-text) |
| `embedding-infer-qwen2-text` | Public run_qwen3_emb via task-local test_demo_embedding_public.py::test_public_demo_embedding_text_entry_cuda; full machine command private | One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; same-engine consistency only; [batch summary](#adaptation-execution-embedding-infer-qwen2-text) |

<a id="adaptation-execution-qwen3-demo-embedding-vl"></a>

### Selected adapted batch: qwen3-demo-embedding-vl

Actual selected result: Single-GPU CUDA exited zero with the vector and original dot-product assertions passed. L1, L2 and L4 passed. L3 is inapplicable to stateless inference.

Configuration: Qwen3-VL-Embedding-2B; Original text and text-with-JPEG requests, two 2048-dimensional embeddings; BF16, FlashAttention 2, one RTX 4090; Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13.

Reference and tolerance: Independent native PyTorch CUDA, cosine 0.999321, max abs 0.003174, score abs 0.008539.

Actual tool / command boundary: Pinned demo_embedding.py entry run_qwen3_vl_emb. Execution details in the linked evidence.

Limit: Scope covers the recorded original inputs, model, precision and task-local runtime.

[Bounded local evidence](cuda-evidence/qwen3-demo-embedding-cuda.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-qwen3-demo-embedding-text"></a>

### Selected adapted batch: qwen3-demo-embedding-text

Actual selected result: Single-GPU CUDA exited zero with the vector and original dot-product assertions passed. L1, L2 and L4 passed. L3 is inapplicable to stateless inference.

Configuration: Qwen3-Embedding-4B; Original capital-of-China query and passage, two 2560-dimensional embeddings; FP16, FlashAttention 2, one RTX 4090; Pinned Swift ff512877, Transformers 4.57.6, task-local Jittor 2.0.2, CUDA 13.

Reference and tolerance: Independent native PyTorch CUDA, cosine 0.999997, max abs 0.000427, score abs 0.000600.

Actual tool / command boundary: Pinned demo_embedding.py entry run_qwen3_emb. Execution details in the linked evidence.

Limit: Scope covers the recorded original inputs, model, precision and task-local runtime.

[Bounded local evidence](cuda-evidence/qwen3-demo-embedding-cuda.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-embedding-infer-qwen2-text"></a>

### Selected adapted batch: embedding-infer-qwen2-text

Actual selected result: One selected CUDA test passed, zero failed or skipped, exit 0 and fallback 0; same-engine consistency only. L1/L4 bounded pass; independent L2 pending; L3 not applicable to inference-only function.

Configuration: Qwen2-0.5B local embedding checkpoint substituted for original Qwen3-Embedding-4B; Two fixed public text inputs through run_qwen3_emb; two finite 896-dimensional embeddings; FP32 eager; original example FP16 and flash_attention_2; Public demo file matches ff512877, but tested installed Swift source is earlier 88d72795; task-local runtime.

Reference and tolerance: Fresh-engine and direct same-Swift-TransformersEngine comparisons had zero difference at rtol 1e-5, atol 1e-6; independent native PyTorch L2 absent.

Actual tool / command boundary: Public run_qwen3_emb via task-local test_demo_embedding_public.py::test_public_demo_embedding_text_entry_cuda; full machine command private.

Limit: The historical batch covers the substituted local checkpoint and same-engine consistency.

[Bounded local evidence](cuda-evidence/embedding-infer-qwen2-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-demo-grounding-py"></a>

## Visual grounding inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Original Qwen2.5-VL-7B-Instruct, swift/test_grounding adapter, BF16, animal.png; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Official single-image evidence](cuda-evidence/grounding-animal-qwen25-vl-local.md) | The fixed linked animal.png example ran successfully for this task-local CUDA configuration: L1, geometric L2 and workflow L4; L3 is not applicable. The Swift loader and Jittor fixes are delivered to their personal source branches. The exact-output failure and the cancelled optional extension remain preserved. The task-local Swift loader and Jittor fixes are not repository default pins; no other image, model or public performance claim. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

The fixed upstream example uses only `animal.png`. Review the original CUDA output with class and object-count checks, one-to-one box matching, IoU ≥ 0.95 and coordinate error ≤ max(2 pixels, 0.2% of the corresponding side). The roughly 30-image extension is optional material, not a completion requirement. Earlier strict-output failures and extension logs remain preserved. The delivered task-local source and bounded result are recorded below.


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_grounding.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py) | [Bounded result](cuda-evidence/grounding-animal-qwen25-vl-local.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `grounding-animal-qwen25-vl` | Qwen2.5-VL-7B-Instruct with swift/test_grounding adapter, Original animal.png, Task: Object Detection; four sheep boxes in a 1036×756 image, BF16 CUDA, Pinned official Swift ff512877 with a task-local Swift adapter-loader fix and Jittor Conv3d dtype fix; both personal source branches delivered | Independent native PyTorch on the same original model, adapter and image; four matched sheep boxes, minimum IoU 0.9954 and maximum coordinate difference 1 pixel; required IoU ≥ 0.95 and error ≤ max(2 pixels, 0.2% of side) | Fixed linked example: L1 and geometric L2 passed, inference L3 not applicable, legacy workflow L4 passed; public performance not claimed; Only this original image, model and adapter on task-local patched runtime. earlier exact-output failure and stopped optional extension remain visible; repository default runtime and other images are unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `grounding-animal-qwen25-vl` | Original unmodified examples/infer/demo_grounding.py under a task-local runner with one CUDA GPU; exact machine-specific launcher retained privately | Completed original CUDA invocation exited 0; four boxes and image assertions passed, fallback 0. A separate optional extension was stopped after its original-image stage; its outer exit is not counted as a pass; [batch summary](#adaptation-execution-grounding-animal-qwen25-vl) |

<a id="adaptation-execution-grounding-animal-qwen25-vl"></a>

### Selected adapted batch: grounding-animal-qwen25-vl

Actual selected result: Completed original CUDA invocation exited 0; four boxes and image assertions passed, fallback 0. A separate optional extension was stopped after its original-image stage; its outer exit is not counted as a pass. Fixed linked example: L1 and geometric L2 passed, inference L3 not applicable, legacy workflow L4 passed; public performance not claimed.

Configuration: Qwen2.5-VL-7B-Instruct with swift/test_grounding adapter; Original animal.png, Task: Object Detection; four sheep boxes in a 1036×756 image; BF16 CUDA; Pinned official Swift ff512877 with a task-local Swift adapter-loader fix and Jittor Conv3d dtype fix; both personal source branches delivered.

Reference and tolerance: Independent native PyTorch on the same original model, adapter and image; four matched sheep boxes, minimum IoU 0.9954 and maximum coordinate difference 1 pixel; required IoU ≥ 0.95 and error ≤ max(2 pixels, 0.2% of side).

Actual tool / command boundary: Original unmodified examples/infer/demo_grounding.py under a task-local runner with one CUDA GPU; exact machine-specific launcher retained privately.

Limit: Only this original image, model and adapter on task-local patched runtime. earlier exact-output failure and stopped optional extension remain visible; repository default runtime and other images are unverified.

[Bounded local evidence](cuda-evidence/grounding-animal-qwen25-vl-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-demo-mllm-py"></a>

## Multimodal inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-Omni-7B BF16, two RTX 4090 GPUs, Transformers FlashAttention 2, default audio batch and both streaming formats | Verified · 1 configuration | [Dual-GPU receipt 208861.0](cuda-evidence/demo-mllm-dual-cuda-208861.json) · [Reproduction](../tools/task_demo_mllm_dual_cuda/run.sh) | The 1,000 ordered requests and both streaming forms passed against independent PyTorch. Both GPUs executed model layers in every phase. Coverage is limited to the recorded task-local runtime and audio input path. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#multimodal-inference)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_mllm.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py) | [Bounded result](cuda-evidence/demo-mllm-dual-cuda-208861.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-Omni-7B BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-mllm-py) |

<a id="examples-infer-demo-reranker-py"></a>

## Reranker inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Original Qwen3 text FP16 and Qwen3-VL visual BF16 models; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 2 configurations | [Bounded original text evidence](cuda-evidence/reranker-infer-qwen3-text-local.md)<br>[Bounded original visual evidence](cuda-evidence/reranker-infer-qwen3-vl-local.md) | The fixed linked example is complete for two tested CUDA configurations: the default visual function and the separately invoked text function. Each has bounded L1/L2/L4 evidence; L3 is not applicable. Task-local math attention implements the flash_attention_2 interface; native fused FA2 is unverified. A separate broader core gate failed on baseline/build prerequisites and is outside this example acceptance; other inputs and earlier failures remain visible. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_reranker.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py) | [Bounded result](cuda-evidence/reranker-infer-qwen3-vl-local.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `reranker-qwen3-text` | Original public Qwen3-Reranker-4B weights, One fixed query/document from the official text function, 85 encoded tokens; local weights path only replaces remote model ID, FP16, Swift ff512877 / 4.5.2; task-local Jittor/compat 507742d; independent PyTorch 2.11 CPU reference | Independent native PyTorch CPU score 0.9982008934 versus CUDA 0.9982177615; absolute difference 0.0000168681 <= 0.005 | Bounded L1/L2/L4 for the original Qwen3 text recipe; L3 not applicable without training state; One text input only; the text function is commented out in the default file but was invoked separately. The flash_attention_2 API uses a task-local math backend; other inputs, native fused FA2 and broader core checks are outside this acceptance |
| `reranker-qwen3-vl-visual` | Original public Qwen3-VL-Reranker-2B weights and official image, One multimodal input from the pinned run_qwen3_vl_reranker function; candidate and reference use the same tensors, BF16, Swift ff512877 / 4.5.2; Jittor/compat source 1d45b307; independent PyTorch 2.11 CUDA eager reference | Independent native PyTorch CUDA eager score 0.7772998800 versus adapted 0.7742131352; absolute difference 0.0030867457 <= 0.01 | Bounded L1/L2/L4 for one original Qwen3-VL visual input; L3 not applicable without training state; One multimodal input only; this is the default function when the fixed file runs directly. The flash_attention_2 API uses a task-local math backend, without a native fused FA2 claim. A native SDPA comparison exceeded the 0.01 tolerance; independent eager passed without changing it. Other inputs and broader core checks are outside this acceptance |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `reranker-qwen3-text` | Pinned run_qwen3_reranker public function with verified local public weights and explicit qwen3_reranker type for path disambiguation; task-local launcher and full machine command retained privately | Selected one-GPU CUDA candidate and independent CPU reference both exited zero; fallback 0; earlier startup failures retained; [batch summary](#adaptation-execution-reranker-qwen3-text) |
| `reranker-qwen3-vl-visual` | Pinned run_qwen3_vl_reranker function with verified local public weights and official image; task-local math attention compatibility and machine-specific launcher retained privately | One-GPU CUDA visual function and independent native CUDA eager reference both exited zero; fallback 0; earlier GQA/import and SDPA numerical failures retained; [batch summary](#adaptation-execution-reranker-qwen3-vl-visual) |

<a id="adaptation-execution-reranker-qwen3-text"></a>

### Selected adapted batch: reranker-qwen3-text

Actual selected result: Selected one-GPU CUDA candidate and independent CPU reference both exited zero; fallback 0; earlier startup failures retained. Bounded L1/L2/L4 for the original Qwen3 text recipe; L3 not applicable without training state.

Configuration: Original public Qwen3-Reranker-4B weights; One fixed query/document from the official text function, 85 encoded tokens; local weights path only replaces remote model ID; FP16; Swift ff512877 / 4.5.2; task-local Jittor/compat 507742d; independent PyTorch 2.11 CPU reference.

Reference and tolerance: Independent native PyTorch CPU score 0.9982008934 versus CUDA 0.9982177615; absolute difference 0.0000168681 <= 0.005.

Actual tool / command boundary: Pinned run_qwen3_reranker public function with verified local public weights and explicit qwen3_reranker type for path disambiguation; task-local launcher and full machine command retained privately.

Limit: One text input only; the text function is commented out in the default file but was invoked separately. The flash_attention_2 API uses a task-local math backend; other inputs, native fused FA2 and broader core checks are outside this acceptance.

[Bounded local evidence](cuda-evidence/reranker-infer-qwen3-text-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="adaptation-execution-reranker-qwen3-vl-visual"></a>

### Selected adapted batch: reranker-qwen3-vl-visual

Actual selected result: One-GPU CUDA visual function and independent native CUDA eager reference both exited zero; fallback 0; earlier GQA/import and SDPA numerical failures retained. Bounded L1/L2/L4 for one original Qwen3-VL visual input; L3 not applicable without training state.

Configuration: Original public Qwen3-VL-Reranker-2B weights and official image; One multimodal input from the pinned run_qwen3_vl_reranker function; candidate and reference use the same tensors; BF16; Swift ff512877 / 4.5.2; Jittor/compat source 1d45b307; independent PyTorch 2.11 CUDA eager reference.

Reference and tolerance: Independent native PyTorch CUDA eager score 0.7772998800 versus adapted 0.7742131352; absolute difference 0.0030867457 <= 0.01.

Actual tool / command boundary: Pinned run_qwen3_vl_reranker function with verified local public weights and official image; task-local math attention compatibility and machine-specific launcher retained privately.

Limit: One multimodal input only; this is the default function when the fixed file runs directly. The flash_attention_2 API uses a task-local math backend, without a native fused FA2 claim. A native SDPA comparison exceeded the 0.01 tolerance; independent eager passed without changing it. Other inputs and broader core checks are outside this acceptance.

[Bounded local evidence](cuda-evidence/reranker-infer-qwen3-vl-local.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-infer-demo-reward-model-py"></a>

## Reward-model inference

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

<a id="history-examples-infer-demo-reward-model-py"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/infer/demo_reward_model.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py) | `Shanghai_AI_Laboratory/internlm2-1_8b-reward` | Reward-model inference. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | InternLM2 reward; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | InternLM2 reward; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-infer-demo-reward-model-py) |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## Reasoning output parsing

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen3-8B BF16, single RTX 4090, vLLM PIECEWISE, original non-streaming and streaming prompts | Verified · 1 configuration | [GPU receipt 201895.0](cuda-evidence/qwen3-reasoning-parser-201895.json) · [Reproduction](../tools/task_qwen3_reasoning_parser/run.sh) | Both original requests passed against an independent native vLLM run. The Jittor task-local adapter recorded zero backend fallbacks and 8,598 CUDA Graph replays with the delivered run.sh. Default installation and performance are outside this result. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/infer/demo_vllm_reasoning_parser.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py) | [Bounded result](cuda-evidence/qwen3-reasoning-parser-201834.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `qwen3-reasoning-parser-201895` | Qwen3-8B, Original non-streaming comparison and streaming addition prompts with thinking enabled, BF16 on one RTX 4090, Swift ff512877, vLLM 0.11.0, Jittor 77f8514f7 | Independent native PyTorch 2.8.0 and vLLM 0.11.0, checking answers, reasoning channels and completion | Workflow and task quality passed. Training and resume do not apply to stateless inference. Performance unmeasured; Scope is the selected single-GPU recipe and task-local versions. Default installation and other configurations remain unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `qwen3-reasoning-parser-201895` | Published run.sh executed the unchanged official script; see the evidence page for the recipe | Both prompts passed, exit 0, zero operator backend fallbacks and 8,598 CUDA Graph replays; [batch summary](#adaptation-execution-qwen3-reasoning-parser-201895) |

<a id="adaptation-execution-qwen3-reasoning-parser-201895"></a>

### Selected adapted batch: qwen3-reasoning-parser-201895

Actual selected result: Both prompts passed, exit 0, zero operator backend fallbacks and 8,598 CUDA Graph replays. Workflow and task quality passed. Training and resume do not apply to stateless inference. Performance unmeasured.

Configuration: Qwen3-8B; Original non-streaming comparison and streaming addition prompts with thinking enabled; BF16 on one RTX 4090; Swift ff512877, vLLM 0.11.0, Jittor 77f8514f7.

Reference and tolerance: Independent native PyTorch 2.8.0 and vLLM 0.11.0, checking answers, reasoning channels and completion.

Actual tool / command boundary: Published run.sh executed the unchanged official script; see the evidence page for the recipe.

Limit: Scope is the selected single-GPU recipe and task-local versions. Default installation and other configurations remain unverified.

[Bounded local evidence](cuda-evidence/qwen3-reasoning-parser-201895.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-multimodal-audio-sh"></a>

## Audio-model fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-Audio-7B-Instruct BF16 LoRA, one RTX 4090, AISHELL-1 validation | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/aishell-audio-sft-200465-200735.md) | All 1,241 steps, final evaluation of 143 rows and full checkpoint verified. Independent parameter-level parity is unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/audio.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh) | [Bounded result](cuda-evidence/aishell-audio-sft-200465-200735.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-Audio-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-audio-sh) |

<a id="examples-train-multimodal-caption-sh"></a>

## Image-captioning fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

<a id="history-examples-train-multimodal-caption-sh"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/multimodal/caption.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | COCO captioning, two BF16 LoRA updates and checkpoint readback. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA, one RTX 4090, COCO 2014 captions | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/coco-caption-sft-200507-200716.md) | All 1,245 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/caption.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh) | [Bounded result](cuda-evidence/coco-caption-sft-200507-200716.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-caption-sh) |

<a id="examples-train-multimodal-grounding-sh"></a>

## Visual-grounding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-VL-7B-Instruct BF16 LoRA, one RTX 4090, COCO visual grounding | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/coco-grounding-sft-201264-201650.md) | All 1,238 steps, final evaluation of 200 rows and full checkpoint verified. Independent parameter-level parity is unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/grounding.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh) | [Bounded result](cuda-evidence/coco-grounding-sft-201264-201650.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-VL-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-grounding-sh) |

<a id="examples-train-multimodal-ocr-sh"></a>

## OCR fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

<a id="history-examples-train-multimodal-ocr-sh"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/train/multimodal/ocr.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh) | `Qwen/Qwen2.5-VL-7B-Instruct` | Handwritten LaTeX OCR with three training samples and one validation sample. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA, one RTX 4090, handwritten LaTeX OCR | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/latex-ocr-sft-200466-200714.md) | All 1,250 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/ocr.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh) | [Bounded result](cuda-evidence/latex-ocr-sft-200466-200714.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-ocr-sh) |

<a id="examples-train-multimodal-video-sh"></a>

## Video-understanding fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16 LoRA, two RTX 4090 GPUs, VideoChatGPT, ZeRO-2 | Verified · 1 configuration | [Dual-GPU training evidence](cuda-evidence/videochatgpt-sft-200387-200715.md) | All 199 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/multimodal/video.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh) | [Bounded result](cuda-evidence/videochatgpt-sft-200387-200715.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multimodal-video-sh) |

<a id="examples-train-full-dft-sh"></a>

## Dynamic fine-tuning (DFT)

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-full-dft-sh)<br>[Separate adapted batch: dft-qwen-four-step](#adaptation-execution-dft-qwen-four-step) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


| Selected CUDA run |
|---|
| [Four BF16 optimizer updates on local Qwen2-0.5B](cuda-evidence/boft-dft-four-step-188171-74.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `dft-qwen-four-step` | Qwen2-0.5B, Public Swift full SFT, enable_dft_loss=True, four optimizer steps, BF16, Swift ff512877; tested core/compat versions pending | Four DFT branch events, maximum difference 5.22e-8; four nonzero gradients and independent checkpoint-4 reload; original tolerance pending | Bounded adapted L1/L2/L3; L4 unverified; Original Math-1.5B/Numina/80GB recipe and multi-GPU untested |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `dft-qwen-four-step` | Task-local strict pytest; original node ID and complete CLI pending | JUnit 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-dft-qwen-four-step) |

<a id="adaptation-execution-dft-qwen-four-step"></a>

### Selected adapted batch: dft-qwen-four-step

Actual selected result: JUnit 1 passed, 0 failed, 0 skipped; fallback 0. Bounded adapted L1/L2/L3; L4 unverified.

Configuration: Qwen2-0.5B; Public Swift full SFT, enable_dft_loss=True, four optimizer steps; BF16; Swift ff512877; tested core/compat versions pending.

Reference and tolerance: Four DFT branch events, maximum difference 5.22e-8; four nonzero gradients and independent checkpoint-4 reload; original tolerance pending.

Actual tool / command boundary: Task-local strict pytest; original node ID and complete CLI pending.

Limit: Original Math-1.5B/Numina/80GB recipe and multi-GPU untested.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/c83a8448128feecbdf2d4e7034a7da4b1c7589ec). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## Multimodal KTO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muon-sh) |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip optimizer training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-optimizer-muonclip-sh) |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-1.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adalora) |

<a id="examples-train-tuners-adapter"></a>

## adapter efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-adapter)<br>[Separate adapted batch: adapter-qwen-downstream](#adaptation-execution-adapter-qwen-downstream) | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `adapter-qwen-downstream` | Qwen2-0.5B, Local Adapter activation, save and independent CUDA reload; input data supplied separately, FP32, Swift ff512877 / 4.5.2; Jittor 2.0.2; tested core/compat identity in earlier public record | Saved adapter versus independent CUDA reload; allclose(atol=rtol=1e-5) | Bounded downstream L1/L3; independent numerical oracle and performance unverified; Unchanged upstream Adapter/LLaMAPro suite was not directly run; formal task count unchanged |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `adapter-qwen-downstream` | tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse; original launcher bash run_activation_cuda.sh; complete environment and CLI pending | Eight independent runs, each 1 passed, 0 failed, 0 skipped; fallback 0; [batch summary](#adaptation-execution-adapter-qwen-downstream) |

<a id="adaptation-execution-adapter-qwen-downstream"></a>

### Selected adapted batch: adapter-qwen-downstream

Actual selected result: Eight independent runs, each 1 passed, 0 failed, 0 skipped; fallback 0. Bounded downstream L1/L3; independent numerical oracle and performance unverified.

Configuration: Qwen2-0.5B; Local Adapter activation, save and independent CUDA reload; input data supplied separately; FP32; Swift ff512877 / 4.5.2; Jittor 2.0.2; tested core/compat identity in earlier public record.

Reference and tolerance: Saved adapter versus independent CUDA reload; allclose(atol=rtol=1e-5).

Actual tool / command boundary: tests/test_adapter_tuner_cuda_integration.py::test_qwen2_adapter_activation_and_saved_state_reuse; original launcher bash run_activation_cuda.sh; complete environment and CLI pending.

Limit: Unchanged upstream Adapter/LLaMAPro suite was not directly run; formal task count unchanged.

[Already-public batch report](https://api.github.com/repos/JittorEcosystem/jittor-ms-swift/git/blobs/79d439042d47f287ce84f7eb473b93dcfc98d615). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-tuners-boft"></a>

## boft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-boft) |

<a id="examples-train-tuners-bone"></a>

## bone efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-bone) |

<a id="examples-train-tuners-dora"></a>

## DoRA efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | synthetic tiny Llama FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | synthetic tiny Llama FP32; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-dora) |

<a id="examples-train-tuners-galore"></a>

## GaLore efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; Source revision in fixed prior record | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-galore) |

<a id="examples-train-tuners-lisa"></a>

## lisa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lisa) |

<a id="examples-train-tuners-llamapro"></a>

## llamapro efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-llamapro) |

<a id="examples-train-tuners-longlora"></a>

## longlora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-lora-ga) |

<a id="examples-train-tuners-neftune"></a>

## neftune efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; Source revision in fixed prior record | Historical pass | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-neftune) |

<a id="examples-train-tuners-olora"></a>

## olora efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-olora) |

<a id="examples-train-tuners-pissa"></a>

## pissa efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Selected configuration in fixed prior record; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa); batch detail pending | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Configuration pending; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-tuners-pissa) |

<a id="examples-train-tuners-reft"></a>

## reft efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16, one RTX 4090, 28 rank-4 LoReFT interventions, eager attention | Verified · 1 configuration | [Full-epoch receipt](cuda-evidence/reft-201194.md) · [Resume receipt](cuda-evidence/reft-resume-214806.md) · [Reproduction](../tools/task_reft_cuda/run.sh) | 63 updates, fresh adapter reload and exact step-1 state restoration passed on the patched stack. Resumed loss met the PyTorch tolerance. The stricter same-backend diagnostic and unpatched default stack remain open. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [Bounded result](cuda-evidence/reft-201194.md) |
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [Bounded result](cuda-evidence/reft-resume-214806.md) |
| [`examples/train/tuners/reft/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft/train.sh) | [Bounded result](cuda-evidence/reft-qwen25-eager-200571.md) |
<a id="examples-train-tuners-unsloth"></a>

## unsloth efficient fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-7B-Instruct BF16 LoRA, 1,000 examples, one RTX 4090 | Verified · 1 configuration | [Official Unsloth comparison](cuda-evidence/unsloth-official-231655.en.md) | The fixed-input first update was compared with PyTorch. Full training finished 63 updates with nonzero LoRA weight changes and zero backend fallback. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `unsloth-official-231655` | Qwen2.5-7B-Instruct, 1,000 swift/self-cognition examples, LoRA rank 8, gradient accumulation 16, one epoch, BF16, Swift ff512877; Unsloth 2026.8.20; Unsloth Zoo 2026.11.13; one RTX 4090 | On 16 identical microbatches the losses were 3.14469 and 3.12559, with a maximum absolute microbatch loss difference of 0.00256 | CUDA training, identical-input comparison, optimizer updates, and the official training workflow passed; Scope is the recorded eager BF16 dense LoRA configuration. Quantization, MoE, and Inductor are unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `unsloth-official-231655` | The official Unsloth train.sh with a task-local compatibility environment | Both completed 63 updates and epoch 1.0. Jittor recorded finite loss, nonzero gradients, updated LoRA weights, and zero backend fallback; [batch summary](#adaptation-execution-unsloth-official-231655) |

<a id="adaptation-execution-unsloth-official-231655"></a>

### Selected adapted batch: unsloth-official-231655

Actual selected result: Both completed 63 updates and epoch 1.0. Jittor recorded finite loss, nonzero gradients, updated LoRA weights, and zero backend fallback. CUDA training, identical-input comparison, optimizer updates, and the official training workflow passed.

Configuration: Qwen2.5-7B-Instruct; 1,000 swift/self-cognition examples, LoRA rank 8, gradient accumulation 16, one epoch; BF16; Swift ff512877; Unsloth 2026.8.20; Unsloth Zoo 2026.11.13; one RTX 4090.

Reference and tolerance: On 16 identical microbatches the losses were 3.14469 and 3.12559, with a maximum absolute microbatch loss difference of 0.00256.

Actual tool / command boundary: The official Unsloth train.sh with a task-local compatibility environment.

Limit: Scope is the recorded eager BF16 dense LoRA configuration. Quantization, MoE, and Inductor are unverified.

[Bounded local evidence](cuda-evidence/unsloth-official-231655.md). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)


<a id="cuda-4090-examples-train-grpo-internal-fipo-sh"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/grpo/internal/fipo.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh) | Insufficient runtime budget | The official recipe uses one epoch over about 72,400 NuminaMath-TIR rows, a single rollout GPU, two sequence-parallel training GPUs and a 4,096-token completion cap. Eight candidates per prompt would require about 3.35 completions per second on the rollout GPU for all 48 hours, before training, checkpointing and resampling. Estimated over budget and not submitted. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)


<a id="cuda-4090-examples-train-grpo-internal-real-sh"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/grpo/internal/real.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh) | Insufficient runtime budget | The official run calls for 2,500 steps. Three RTX 4090s took about 2.7 minutes per step, with roughly 103 training hours remaining at the budget review, exceeding 48 hours. See the [REAL run and stop record](cuda-evidence/real-4090-run.en.md). |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-all-to-all"></a>

## All-to-all parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-multi-gpu"></a>

## Multi-GPU distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-0.5B FP32; [Swift source revision](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e) | Historical pass · 1 config | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu); batch detail pending | Prior bounded result only; current default pins, other models, precisions and topology remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | Selected configuration in fixed prior record; Source revision in fixed prior record | Recheck pending | [Earlier selected record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu); batch detail pending | Historical reuse needs recheck against this repository. |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32; input and tested software identity pending | Independent reference and tolerance pending | Earlier bounded record only; no current-default claim |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-train-multi-gpu) |

<a id="examples-train-multi-node"></a>

## Multi-node distributed training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)


<a id="cuda-4090-examples-train-multi-node"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/train/multi-node/accelerate/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node1.sh) | Multi-node allocation pending | Two nodes with four GPUs each. Confirm joint allocation and inter-node communication. |
| [`examples/train/multi-node/accelerate/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/accelerate/train_node2.sh) | Multi-node allocation pending | Two nodes with four GPUs each. Confirm joint allocation and inter-node communication. |
| [`examples/train/multi-node/deepspeed/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/deepspeed/train.sh) | Multi-node allocation pending | The supplied hostfile uses two nodes with two GPUs each. Confirm joint allocation and inter-node communication. |
| [`examples/train/multi-node/dlc/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/dlc/train.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/multi-node/swift/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node1.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/multi-node/swift/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/swift/train_node2.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/multi-node/torchrun/train_node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node1.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |
| [`examples/train/multi-node/torchrun/train_node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node/torchrun/train_node2.sh) | Insufficient hardware | Qwen2.5-7B-Instruct BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 24.8 GiB per GPU, before gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-train-sequence-parallel"></a>

## Sequence-parallel training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron"></a>

## Megatron supervised fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)


<a id="cuda-4090-examples-megatron"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/multi-node/node1.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node1.sh) | Insufficient hardware | Qwen2.5-14B full Megatron Adam training without offload. Weights, gradients, FP32 master weights and Adam moments total at least about 209 GiB even with BF16 gradients. |
| [`examples/megatron/multi-node/node2.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multi-node/node2.sh) | Insufficient hardware | Qwen2.5-14B full Megatron Adam training without offload. Weights, gradients, FP32 master weights and Adam moments total at least about 209 GiB even with BF16 gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-dense"></a>

## Megatron dense-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)


<a id="cuda-4090-examples-megatron-dense"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/dense/72b_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/72b_offload.sh) | Insufficient hardware | Qwen2.5-72B full training offloads the optimizer. GPU BF16 weights and gradient buffers alone require about 268 GiB even at two bytes each. |
| [`examples/megatron/dense/qwen3_32b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense/qwen3_32b.sh) | Insufficient hardware | Qwen3-32B full Megatron training uses default Adam with no optimizer offload. Its two FP32 Adam moments alone require about 238 GiB, above the total memory of eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-embedding"></a>

## Megatron embedding training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-export"></a>

## Megatron checkpoint conversion

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)


<a id="cuda-4090-examples-megatron-fp8"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/fp8/benchmark.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/benchmark.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |
| [`examples/megatron/fp8/llm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/llm.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |
| [`examples/megatron/fp8/lora.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/lora.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |
| [`examples/megatron/fp8/quant.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/quant.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |
| [`examples/megatron/fp8/vlm.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8/vlm.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-lora"></a>

## Megatron LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)


<a id="cuda-4090-examples-megatron-lora"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/lora/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/mtp.sh) | Insufficient hardware | [GLM-4.5-Air](https://huggingface.co/zai-org/GLM-4.5-Air) has 106B parameters. The unquantized BF16 base in the Megatron LoRA recipe takes about 197.4 GiB for weights alone. |
| [`examples/megatron/lora/qwen3_235b.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora/qwen3_235b.sh) | Insufficient hardware | Unquantized 235B BF16 weights require about 438 GiB. With no parameter offload in the recipe, this exceeds about 192 GiB across eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge full and LoRA fine-tuning

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)


<a id="cuda-4090-examples-megatron-mcore-bridge"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/mcore_bridge/full/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge/full/moe.sh) | Insufficient hardware | Qwen3-30B-A3B-Instruct-2507 full Megatron training uses default Adam with no optimizer offload. Its two FP32 Adam moments alone require about 224 GiB, above the total memory of eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-moe"></a>

## Megatron MoE training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)


<a id="cuda-4090-examples-megatron-moe"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/moe/deepseek_v3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/deepseek_v3.sh) | Insufficient hardware | Moonlight-16B-A3B full Megatron Adam training without offload. Weights, gradients, FP32 master weights and Adam moments total at least about 238 GiB even with BF16 gradients. |
| [`examples/megatron/moe/qwen3_moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe/qwen3_moe.sh) | Insufficient hardware | Qwen3-30B-A3B-Base full Megatron training uses default Adam with no optimizer offload. Its two FP32 Adam moments alone require about 224 GiB, above the total memory of eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-multimodal"></a>

## Megatron multimodal training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-reranker"></a>

## Megatron reranker training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-seq-cls"></a>

## Megatron sequence-classification training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)


<a id="cuda-4090-examples-megatron-rlhf-dpo"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/multimodal/moe/full_dpo_offload.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal/moe/full_dpo_offload.sh) | Insufficient hardware | InternVL3.5-30B full DPO loads separate policy and reference weights, with vision and aligner layers frozen. Policy, gradient buffers, reference weights, and the remaining language-model Adam states exceed eight cards. |
| [`examples/megatron/rlhf/dpo/moe.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo/moe.sh) | Insufficient hardware | Qwen3-30B full DPO. Training weights, FP32 gradient buffers, and the separate reference weights need about 224 GiB even with the optimizer fully offloaded. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD knowledge distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO preference optimization

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron Reward-model training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-ray-gkd"></a>

## Ray-orchestrated Megatron GKD distillation

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-ray-grpo"></a>

## Ray-orchestrated Megatron GRPO training

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron pretraining

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron base-to-chat fine-tuning

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)


<a id="cuda-4090-examples-megatron-base-to-chat-sh"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/base_to_chat.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh) | Insufficient hardware | Qwen2.5-14B full Megatron Adam training without offload. Weights, gradients, FP32 master weights and Adam moments total at least about 209 GiB even with BF16 gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-long-text-sh"></a>

## Megatron long-context training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon optimization

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL training

[Official example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## Self-cognition fine-tuning notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-3B-Instruct BF16; single RTX 4090; tested Jittor/compat pin `4b92e2e`; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified | [Default-installation CUDA evidence](../support/evidence/self-cognition-qwen25-default-cuda.md) | All four official entrypoints passed on the default installation at the recorded pins. Both 94-step LoRA runs produced nonzero updates and their checkpoints reloaded for the original inference prompts. Parameter-level L2 and performance remain unmeasured. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

[CUDA diagnostic evidence](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#self-cognition)


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/notebook/qwen2_5-self-cognition/sft.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/sft.sh) | [Bounded result](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/infer.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.sh) | [Bounded result](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/self-cognition-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/self-cognition-sft.ipynb) | [Bounded result](../support/evidence/self-cognition-qwen25-default-cuda.md) |
| [`examples/notebook/qwen2_5-self-cognition/infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition/infer.ipynb) | [Bounded result](../support/evidence/self-cognition-qwen25-default-cuda.md) |
<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## Visual grounding notebook

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2.5-VL-7B-Instruct BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Training and fresh-process reload](cuda-evidence/grounding-notebook-training-cuda.en.md) · [Original public adapter inference](cuda-evidence/grounding-notebook-cuda.en.md) | One RTX 4090 per stage. The original 124-step training completed and the final adapter was reloaded in a fresh process for all 20 validation requests and box rendering. The original public adapter has separate evidence. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-notebook-qwen2vl-ocr"></a>

## OCR notebooks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen2-VL-2B-Instruct BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [OCR Notebook CUDA evidence](cuda-evidence/ocr-notebook-cuda.en.md) | One RTX 4090 for each stage. One training epoch on the original LaTeX OCR split, followed by fresh-process checkpoint reload and all ten Notebook predictions. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/notebook/qwen2vl-ocr/ocr-sft.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/ocr-sft.ipynb) | [Verified](cuda-evidence/ocr-notebook-cuda.en.md) |
| [`examples/notebook/qwen2vl-ocr/infer.ipynb`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr/infer.ipynb) | [Verified](cuda-evidence/ocr-notebook-cuda.en.md) |
<a id="examples-megatron-benchmark"></a>

## Megatron training benchmarks

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)


<a id="cuda-4090-examples-megatron-benchmark"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/megatron/benchmark/deepspeed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark/deepspeed.sh) | Insufficient hardware | Qwen2.5-14B BF16 full training with ZeRO-2 and no offload. At eight GPUs, replicated low-precision weights plus sharded master weights and Adam moments already require about 45.6 GiB per GPU, before gradients. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

<a id="history-examples-models-deepseek-ocr"></a>

### Historical workflow pairs

[Scope and counts](#representative-history)

| Device | Selected script | Model or configuration | Observed scope |
|---|---|---|---|
| Ascend | [`examples/models/deepseek_ocr/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/infer.py) | `deepseek-ai/DeepSeek-OCR` | One image with a 16-token limit for each of standard and streaming inference. |
| Ascend | [`examples/models/deepseek_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr/train.sh) | `deepseek-ai/DeepSeek-OCR` | Handwriting LoRA with three training samples, one validation sample and two updates. |

### Device validation

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | DeepSeek-OCR BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [DeepSeek-OCR CUDA evidence](cuda-evidence/deepseek-ocr-official-cuda.en.md) | Recorded training and base-model inference configurations. Training completed 1,249 updates and 25 evaluations. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | DeepSeek-OCR BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-models-deepseek-ocr) |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | DeepSeek-VL2 Tiny BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [DeepSeek-VL2 CUDA evidence](cuda-evidence/deepseek-vl2-official-cuda.en.md) | One RTX 4090, official handwritten LaTeX OCR LoRA configuration. Three-step PyTorch CUDA comparison, complete training and independent reload passed. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/deepseek_vl2/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2/train.sh) | [Verified](cuda-evidence/deepseek-vl2-official-cuda.en.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `deepseek-vl2-official-cuda` | deepseek-ai/deepseek-vl2-tiny, Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation examples, BF16 LoRA on one RTX 4090, Swift ff512877, Transformers 4.41.2, PEFT 0.11.1 and task-local Jittor 2.0.2 | Independent PyTorch CUDA comparison for three steps, matching input digests for 48 microbatches | Training workflow, short numerical comparison, evaluation and artifact reload; The candidate collates batches serially on the training thread. Scope covers the recorded single-GPU configuration |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `deepseek-vl2-official-cuda` | Pinned train.sh, step-by-step numerical comparison and independent reload | Completed 1,249 updates and returned eight image predictions after checkpoint reload; [batch summary](#adaptation-execution-deepseek-vl2-official-cuda) |

<a id="adaptation-execution-deepseek-vl2-official-cuda"></a>

### Selected adapted batch: deepseek-vl2-official-cuda

Actual selected result: Completed 1,249 updates and returned eight image predictions after checkpoint reload. Training workflow, short numerical comparison, evaluation and artifact reload.

Configuration: deepseek-ai/deepseek-vl2-tiny; Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation examples; BF16 LoRA on one RTX 4090; Swift ff512877, Transformers 4.41.2, PEFT 0.11.1 and task-local Jittor 2.0.2.

Reference and tolerance: Independent PyTorch CUDA comparison for three steps, matching input digests for 48 microbatches.

Actual tool / command boundary: Pinned train.sh, step-by-step numerical comparison and independent reload.

Limit: The candidate collates batches serially on the training thread. Scope covers the recorded single-GPU configuration.

[Bounded local evidence](cuda-evidence/deepseek-vl2-official-cuda.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-models-gemma4"></a>

## Gemma 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)


<a id="cuda-4090-examples-models-gemma4"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/gemma4/diffusion_gemma.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/diffusion_gemma.sh) | Insufficient hardware | [DiffusionGemma](https://huggingface.co/google/diffusiongemma-26B-A4B-it) has 25.2B parameters. ZeRO-2 keeps the full BF16 base on every GPU, about 46.9 GiB per card. |
| [`examples/models/gemma4/gemma4_unified.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/gemma4_unified.sh) | Insufficient hardware | Gemma 4 Unified has about 11.95B parameters and uses lightweight input projections. Megatron full Adam training without offload uses about 200 GiB for BF16 weights, FP32 gradient buffers, master weights and moments. |
| [`examples/models/gemma4/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4/mcore.sh) | Insufficient hardware | Gemma 4 26B A4B has about 25.2B total parameters. With the roughly 0.55B vision encoder frozen, BF16 weights and two FP32 Adam moments for full language-model training already exceed eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)


<a id="cuda-4090-examples-models-glm-4-6v"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/glm-4.6v/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v/mcore.sh) | Insufficient hardware | [GLM-4.6V](https://huggingface.co/zai-org/GLM-4.6V) has 106B parameters. The unquantized BF16 base in the Megatron LoRA recipe takes about 197.4 GiB for weights alone. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | HunyuanOCR BF16 LoRA, handwritten LaTeX OCR, one RTX 4090; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/hunyuan-ocr-216655.en.md) | The official configuration completed 1,250 updates, 25 evaluations, and the final checkpoint with zero fallbacks. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/hunyuan_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr/train.sh) | [Verified](cuda-evidence/hunyuan-ocr-216655.en.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `hunyuan-ocr-216655` | Tencent-Hunyuan/HunyuanOCR, Official handwritten LaTeX OCR, 19,987 training and 13 evaluation examples, four workers, BF16 LoRA on one RTX 4090, Swift ff512877, Transformers 82a06db, Jittor 2.0.2 and task compatibility patches | Independent PyTorch ran the same recipe; final eval loss 0.231417 versus 0.177356 | Selected training workflow, task metrics, multi-step updates, and checkpoint save; Scope is the recorded single-GPU recipe. Per-LoRA-tensor gradient values and fresh-process resume were unmeasured |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `hunyuan-ocr-216655` | Pinned train.sh through the Hunyuan-OCR runner | Completed 1,250 updates, 25 evaluations, and the final checkpoint with zero fallbacks; [batch summary](#adaptation-execution-hunyuan-ocr-216655) |

<a id="adaptation-execution-hunyuan-ocr-216655"></a>

### Selected adapted batch: hunyuan-ocr-216655

Actual selected result: Completed 1,250 updates, 25 evaluations, and the final checkpoint with zero fallbacks. Selected training workflow, task metrics, multi-step updates, and checkpoint save.

Configuration: Tencent-Hunyuan/HunyuanOCR; Official handwritten LaTeX OCR, 19,987 training and 13 evaluation examples, four workers; BF16 LoRA on one RTX 4090; Swift ff512877, Transformers 82a06db, Jittor 2.0.2 and task compatibility patches.

Reference and tolerance: Independent PyTorch ran the same recipe; final eval loss 0.231417 versus 0.177356.

Actual tool / command boundary: Pinned train.sh through the Hunyuan-OCR runner.

Limit: Scope is the recorded single-GPU recipe. Per-LoRA-tensor gradient values and fresh-process resume were unmeasured.

[Bounded local evidence](cuda-evidence/hunyuan-ocr-216655.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-models-internvl3"></a>

## InternVL3 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | InternVL3-8B BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Training and reload evidence](cuda-evidence/internvl3-8b-training.en.md) | A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-keye"></a>

## Keye model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-llama4"></a>

## Llama 4 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)


<a id="cuda-4090-examples-models-llama4"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/llama4/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4/mcore.sh) | Insufficient hardware | Llama 4 Scout LoRA still loads the base model’s approximately 109B total parameters. With no parameter offload or quantization in this Megatron recipe, BF16 weights need about 203 GiB. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | MiniCPM-V-4.6 BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [MiniCPM-V CUDA evidence](cuda-evidence/minicpmv-official-cuda.en.md) | One RTX 4090, official BF16 LoRA run with 1,250 updates and 25 evaluations. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/minicpmv/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv/train.sh) | [Verified](cuda-evidence/minicpmv-official-cuda.en.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `minicpmv-official-cuda` | OpenBMB/MiniCPM-V-4.6, Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation samples, BF16 LoRA on one RTX 4090, Swift ff512877, Transformers 5.7.0, PEFT 0.18.1 and task-local Jittor 2.0.2 | Independent native PyTorch CUDA epoch on the same task with 25 evaluations | Single-GPU training, metric comparison, evaluation and checkpoint resume; The run resumed at step 100 with a CUDA depthwise convolution for the recorded configuration |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `minicpmv-official-cuda` | Pinned train.sh, runtime audit, per-step comparison and checkpoint validation | Completed 1,250 updates and 25 evaluations, with 372 finite nonzero LoRA tensor changes and zero backend fallbacks; [batch summary](#adaptation-execution-minicpmv-official-cuda) |

<a id="adaptation-execution-minicpmv-official-cuda"></a>

### Selected adapted batch: minicpmv-official-cuda

Actual selected result: Completed 1,250 updates and 25 evaluations, with 372 finite nonzero LoRA tensor changes and zero backend fallbacks. Single-GPU training, metric comparison, evaluation and checkpoint resume.

Configuration: OpenBMB/MiniCPM-V-4.6; Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation samples; BF16 LoRA on one RTX 4090; Swift ff512877, Transformers 5.7.0, PEFT 0.18.1 and task-local Jittor 2.0.2.

Reference and tolerance: Independent native PyTorch CUDA epoch on the same task with 25 evaluations.

Actual tool / command boundary: Pinned train.sh, runtime audit, per-step comparison and checkpoint validation.

Limit: The run resumed at step 100 with a CUDA depthwise convolution for the recorded configuration.

[Bounded local evidence](cuda-evidence/minicpmv-official-cuda.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-models-nemotron"></a>

## Nemotron model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)


<a id="cuda-4090-examples-models-nemotron"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/nemotron/lora_sft_hf.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron/lora_sft_hf.sh) | Insufficient hardware | 30B BF16 LoRA with ZeRO-2 replicates the full base weights, about 56 GiB per GPU. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-ovis2"></a>

## Ovis2 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Ovis2.5-2B BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Ovis2 CUDA evidence](cuda-evidence/ovis2-official-cuda.en.md) | One RTX 4090, official BF16 LoRA run with 1,250 updates and 25 evaluations. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/ovis2/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2/train.sh) | [Verified](cuda-evidence/ovis2-official-cuda.en.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `ovis2-official-cuda` | AIDC-AI/Ovis2.5-2B, Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation samples, BF16 LoRA on one RTX 4090, Swift ff512877, Transformers 4.51.3 and task-local Jittor 2.0.2 | Independent native PyTorch CUDA epoch on the same task with 25 evaluations | Single-GPU training, metric comparison, evaluation and checkpoint saving; The frozen vision encoder processes images separately while preserving the recorded FlashAttention and padding-free configuration |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `ovis2-official-cuda` | Pinned train.sh, runtime audit, per-step comparison and checkpoint validation | Completed 1,250 updates and 25 evaluations, with 392 finite nonzero LoRA tensor changes and zero backend fallbacks; [batch summary](#adaptation-execution-ovis2-official-cuda) |

<a id="adaptation-execution-ovis2-official-cuda"></a>

### Selected adapted batch: ovis2-official-cuda

Actual selected result: Completed 1,250 updates and 25 evaluations, with 392 finite nonzero LoRA tensor changes and zero backend fallbacks. Single-GPU training, metric comparison, evaluation and checkpoint saving.

Configuration: AIDC-AI/Ovis2.5-2B; Official handwritten LaTeX OCR subset, 19,987 training and 13 evaluation samples; BF16 LoRA on one RTX 4090; Swift ff512877, Transformers 4.51.3 and task-local Jittor 2.0.2.

Reference and tolerance: Independent native PyTorch CUDA epoch on the same task with 25 evaluations.

Actual tool / command boundary: Pinned train.sh, runtime audit, per-step comparison and checkpoint validation.

Limit: The frozen vision encoder processes images separately while preserving the recorded FlashAttention and padding-free configuration.

[Bounded local evidence](cuda-evidence/ovis2-official-cuda.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | PaddleOCR-VL-1.6 BF16 LoRA, handwritten LaTeX OCR, one RTX 4090; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Single-GPU training evidence](cuda-evidence/paddleocr-vl16-215899.en.md) | Official configuration completed 125 updates and three evaluations, with 252 LoRA updates and zero fallbacks. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/paddle_ocr/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr/train.sh) | [Verified](cuda-evidence/paddleocr-vl16-215899.en.md) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| `paddleocr-vl16-215899` | PaddleOCR-VL-1.6, Official handwritten LaTeX OCR subset of 2,000 examples, padding-free batches and four workers, BF16 LoRA on one RTX 4090, Swift ff512877, Transformers 5.2.0, Jittor 2.0.2 and the task compatibility patch | PyTorch job 215005 completed the same recipe; final eval loss 0.200090 versus 0.200255 | Selected workflow, task quality, multi-step updates and final checkpoint passed; Fresh-process resume and synchronized performance were unmeasured |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| `paddleocr-vl16-215899` | Pinned train.sh through the published PaddleOCR runner | Job 215899 completed all 125 updates and three evaluations with zero fallbacks; [batch summary](#adaptation-execution-paddleocr-vl16-215899) |

<a id="adaptation-execution-paddleocr-vl16-215899"></a>

### Selected adapted batch: paddleocr-vl16-215899

Actual selected result: Job 215899 completed all 125 updates and three evaluations with zero fallbacks. Selected workflow, task quality, multi-step updates and final checkpoint passed.

Configuration: PaddleOCR-VL-1.6; Official handwritten LaTeX OCR subset of 2,000 examples, padding-free batches and four workers; BF16 LoRA on one RTX 4090; Swift ff512877, Transformers 5.2.0, Jittor 2.0.2 and the task compatibility patch.

Reference and tolerance: PyTorch job 215005 completed the same recipe; final eval loss 0.200090 versus 0.200255.

Actual tool / command boundary: Pinned train.sh through the published PaddleOCR runner.

Limit: Fresh-process resume and synchronized performance were unmeasured.

[Bounded local evidence](cuda-evidence/paddleocr-vl16-215899.json). The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)


<a id="cuda-4090-examples-models-qwen3-5"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/qwen3_5/fp8.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/fp8.sh) | Insufficient hardware | Transformer Engine FP8 block scaling requires Hopper or newer. |
| [`examples/models/qwen3_5/packing.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5/packing.sh) | Insufficient hardware | Qwen3.5-35B full training retains BF16 base weights, FP32 gradient buffers, and about 36% of Adam state on GPU. This exceeds eight cards even with the vision components frozen. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)


<a id="cuda-4090-examples-models-qwen3-next"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/qwen3_next/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mcore.sh) | Original GPU layout needs adjustment | The [model config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json) has 48 layers and 512 experts per layer, giving about 144 GiB of BF16 expert weights. EP=4 and expert TP=1 put at least 36 GiB on each GPU. More data-parallel replicas leave the shard size unchanged. |
| [`examples/models/qwen3_next/mtp.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next/mtp.sh) | Original GPU layout needs adjustment | The [model config](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct/blob/main/config.json) has 48 layers and 512 experts per layer, giving about 144 GiB of BF16 expert weights. EP=4 and expert TP=1 put at least 36 GiB on each GPU. More data-parallel replicas leave the shard size unchanged. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | No accepted selected configuration | Unverified | — | No device-wide claim |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen3-TTS-12Hz-1.7B-Base BF16; [Swift source revision](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2) | Verified · 1 configuration | [Qwen3-TTS CUDA evidence](cuda-evidence/qwen3-tts-official-cuda.en.md) | Two RTX 4090s, 103 BF16 full-training updates and synthesis from the final checkpoint. Codec parity was tested separately with cuDNN TF32 disabled. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/qwen3_tts/prepare_data.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/prepare_data.py) | [Verified](cuda-evidence/qwen3-tts-official-cuda.en.md#audio-encoding) |
| [`examples/models/qwen3_tts/train.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/train.sh) | [Verified](cuda-evidence/qwen3-tts-official-cuda.en.md#full-fine-tuning) |
| [`examples/models/qwen3_tts/infer.py`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts/infer.py) | [Verified](cuda-evidence/qwen3-tts-official-cuda.en.md#checkpoint-synthesis) |
Selected configurations:

| Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit |
|---|---|---|---|
| NVIDIA / CUDA | Qwen3-TTS-12Hz-1.7B-Base BF16; input and tested software identity pending | Independent reference and tolerance pending | Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified |

| Configuration | Actual tool / command | Result and evidence |
|---|---|---|
| Earlier selected record | Actual tool, node ID and complete command pending | [Fixed earlier public chapter](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.md#examples-models-qwen3-tts) |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL model examples

[Official example](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)


<a id="cuda-4090-examples-models-qwen3-vl"></a>

### RTX 4090 original configurations

| Official script | RTX 4090 × ≤8 | Reason |
|---|---|---|
| [`examples/models/qwen3_vl/mcore.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore.sh) | Insufficient hardware | Unquantized 235B BF16 weights require about 438 GiB. With no parameter offload in the recipe, this exceeds about 192 GiB across eight cards. |
| [`examples/models/qwen3_vl/mcore_full.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mcore_full.sh) | Insufficient hardware | 30B-class BF16 full training offloads only 20% of Adam. At 30B parameters, weights plus both remaining FP32 Adam moments total about 235 GiB, above the capacity of eight cards. |
| [`examples/models/qwen3_vl/transformers.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/transformers.sh) | Insufficient hardware | Unquantized 235B BF16 weights require about 438 GiB. With no parameter offload in the recipe, this exceeds about 192 GiB across eight cards. |

| Device | Selected configuration / source | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No accepted selected configuration | Unverified | — | No device-wide claim |
| NVIDIA / CUDA | Qwen3-VL-4B mixed on two RTX 4090 GPUs and Qwen3-VL-30B-A3B ZeRO-3 on four, BF16 LoRA, zero candidate DataLoader workers | Partially verified | [CUDA receipts](cuda-evidence/qwen3-vl-training-4090.md) · [Reproduction](../tools/task_qwen3_vl_cuda/run.sh) | 273 and 625 updates completed with independent PyTorch comparisons and checkpoint saving. Mixed retained packing and disabled asynchronous execution. ZeRO-3 used CPU parameter-shard offload. The other three scripts, resume and performance remain unverified. |
| AMD / ROCm | No accepted selected configuration | Unverified | — | No device-wide claim |
| Ascend | No accepted selected configuration | Unverified | — | No device-wide claim |


Previously published selected entrypoint evidence (bounded to each linked configuration):

| Official entrypoint | Published result |
|---|---|
| [`examples/models/qwen3_vl/mixed.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/mixed.sh) | [Bounded result](cuda-evidence/qwen3-vl-training-4090.md#mixed) |
| [`examples/models/qwen3_vl/zero3.sh`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl/zero3.sh) | [Bounded result](cuda-evidence/qwen3-vl-training-4090.md#zero3) |
<a id="execution-results"></a>

## Execution results

These are reviewed public-field extracts from original official pytest receipts. Each batch is separate: retries and native references are not added to selected-node coverage. Full private logs, machine paths and internal receipt hashes are not published. `$CANDIDATE_PY` and `$ORACLE_PY` denote the actual candidate/reference interpreters; `$EVIDENCE` denotes the original output root; `$LOCAL_WRAPPER` denotes an unpublished task-local wrapper. Commands below retain the actual CLI arguments after replacing path roots and omitting shell stdout redirection. Run from the pinned Swift checkout with the matching isolated environment. The public [runner](../tools/run_upstream_tests.py) and [testing notes](testing.en.md) describe the repository entry.

[Public redacted batch index](../support/public-unit-executions.json)

<a id="execution-cpu-logic-candidate"></a>

### Jittor · cpu-logic-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/candidate.json"
```

Original task launcher: `run_candidate_cpu_logic.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-cpu-logic-oracle"></a>

### Independent PyTorch · cpu-logic-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 6 | 6 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_missing_memory_api_returns_zero`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_model_parallel_reports_per_device_maximum`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/utils/test_max_reserved_memory.py::TestMaxReservedMemory::test_non_model_parallel_uses_current_device`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_max_reserved_memory.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_caps_requested_tokens_to_available_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_longer_than_context`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)
- [`tests/infer/test_infer_engine_limits.py::TestInferEngineLimits::test_rejects_prompt_that_leaves_no_generation_space`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_infer_engine_limits.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_max_reserved_memory.py' --node 'tests/infer/test_infer_engine_limits.py' --output "$EVIDENCE/cpu-logic/oracle.json"
```

Original task launcher: `run_oracle_cpu_logic.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-data-preprocess7-candidate-v1-official"></a>

### Jittor · data-preprocess7-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_data_preprocess7.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments' --node 'tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-data-preprocess7-native-v1-junit"></a>

### Independent PyTorch · data-preprocess7-native-v1-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 7 | 7 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_sft_dataset_encode" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_truncation_max_length" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_data_collator_padding" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_multi_turn_messages" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_tool_message" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_nested_tool_arguments" "$UPSTREAM/tests/general/test_data_preprocess.py::TestDataPreprocess::test_packing_dataset" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_data_preprocess7.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-full-sft-minimal-candidate-v1-official"></a>

### Jittor · full-sft-minimal-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_full_sft_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_full_sft_minimal' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-full-sft-minimal-native-v1-junit"></a>

### Independent PyTorch · full-sft-minimal-native-v1-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_full_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_full_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_full_sft_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-importance-candidate"></a>

### Jittor · importance-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/candidate.json"
```

Original task launcher: `run_candidate_importance.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-importance-oracle"></a>

### Independent PyTorch · importance-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 16 | 16 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_token_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_truncate_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_sequence_mask_basic`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_threshold_sensitivity`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_completion_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_edge_cases`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestVLLMImportanceSampling::test_safety_bound`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_uniform_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_ess_varied_weights`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_truncate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_token_mask`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestISCorrectionMetrics::test_clipped_frac_sequence_level`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_kl_divergence_same_policy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_k3_kl_estimator`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)
- [`tests/train/test_vllm_importance_sampling_basic.py::TestOffpolicyMetrics::test_chi2_divergence`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_vllm_importance_sampling_basic.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_vllm_importance_sampling_basic.py' --output "$EVIDENCE/importance/oracle.json"
```

Original task launcher: `run_oracle_importance.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-lora-sft-minimal-candidate-v1-official"></a>

### Jittor · lora-sft-minimal-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_lora_sft_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sft.py::test_lora_sft_minimal' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-lora-sft-minimal-native-v1-junit"></a>

### Independent PyTorch · lora-sft-minimal-native-v1-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_sft.py::test_lora_sft_minimal" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_lora_sft_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-messages-host4-candidate-v1-official"></a>

### Jittor · messages-host4-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash' --node 'tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_messages_host4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-messages-host4-native-v1-junit"></a>

### Independent PyTorch · messages-host4-native-v1-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_empty_rejected_messages_does_not_crash" "$UPSTREAM/tests/general/test_data_preprocess.py::TestRejectedMessagesPreprocess::test_valid_rejected_messages_preserved" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_parallel_tool_calls" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_is_auto_detected" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_messages_host4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-multi-teacher-candidate"></a>

### Jittor · multi-teacher-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate.json"
```

Original task launcher: `run_candidate_multi_teacher.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-multi-teacher-candidate-l2"></a>

### Jittor · multi-teacher-candidate-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/candidate-l2.json"
```

Original task launcher: `run_candidate_multi_teacher_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-multi-teacher-oracle"></a>

### Independent PyTorch · multi-teacher-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle.json"
```

Original task launcher: `run_oracle_multi_teacher.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-multi-teacher-oracle-l2"></a>

### Independent PyTorch · multi-teacher-oracle-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_no_teacher`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_scalar_coef`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef::test_zero_coef_no_injection`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_multi_teacher.py::TestExpandAdvantageScalarCoef' --output "$EVIDENCE/multi-teacher/oracle-l2.json"
```

Original task launcher: `run_oracle_multi_teacher_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-candidate-v1-official"></a>

### Jittor · pretrain-minimal-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 0 | 1 | 0 | 0 | 1 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Failure boundary: Original training node failed because the compatibility layer lacked a real SummaryWriter implementation.

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original command cannot be independently recovered from the retained runner.

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: original command not independently recoverable from retained current runner; public reproduction entry only.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Public reproduction entry; original command is not recoverable, so equivalence is unverified:

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-candidate-v2-official"></a>

### Jittor · pretrain-minimal-candidate-v2-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original command cannot be independently recovered from the retained runner.

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: original command not independently recoverable from retained current runner; public reproduction entry only.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Public reproduction entry; original command is not recoverable, so equivalence is unverified:

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-candidate-v3-official"></a>

### Jittor · pretrain-minimal-candidate-v3-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_pretrain_candidate_resolver.py" --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_pretrain_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_pt.py::test_pretrain_minimal' --output "$EVIDENCE/official.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-native-junit"></a>

### Independent PyTorch · pretrain-minimal-native-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | Unverified | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: Original native node failed during ModelScope model resolution.

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original command cannot be independently recovered from the retained runner.

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: historical original command and process exit not independently recoverable from retained runner; JUnit/console still retained.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-native-v2-junit"></a>

### Independent PyTorch · pretrain-minimal-native-v2-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 0 | 1 | 0 | 0 | Unverified | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: Original native node failed because Value.__init__ required a missing dtype argument.

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original command cannot be independently recovered from the retained runner.

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: historical original command and process exit not independently recoverable from retained runner; JUnit/console still retained.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-pretrain-minimal-native-v3-junit"></a>

### Independent PyTorch · pretrain-minimal-native-v3-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p pretrain_native_observer "$UPSTREAM/tests/train/test_pt.py::test_pretrain_minimal" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_pretrain_minimal.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-provider-messages-host3-candidate-v1-official"></a>

### Jittor · provider-messages-host3-candidate-v1-official

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks' --node 'tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks' --output "$EVIDENCE/official.json"
```

Original task launcher: `run_candidate_provider_messages_host3.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-provider-messages-host3-native-v1-junit"></a>

### Independent PyTorch · provider-messages-host3-native-v1-junit

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch version not recorded; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)
- [`tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_data_preprocess.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_openai_multimodal_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_content_blocks" "$UPSTREAM/tests/general/test_data_preprocess.py::TestProviderMessagesPreprocess::test_anthropic_multimodal_content_blocks" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_oracle_provider_messages_host3.sh`. Task-local launcher is not included in this public repository.

Command provenance: original native pytest CLI arguments with private interpreter/source/output roots represented by variables; shell stdout redirection omitted.

Run boundary: Native reference JUnit; setup/call/teardown phases not separately encoded by this JUnit. Not a Jittor acceptance claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-build-cuda"></a>

### Jittor · ray-gkd-candidate-build-cuda

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/candidate-build-cuda.json"
```

Original task launcher: `run_candidate_ray_gkd_build_cuda.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-cpu4"></a>

### Jittor · ray-gkd-candidate-cpu4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/candidate-cpu4.json"
```

Original task launcher: `run_candidate_ray_gkd_cpu4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-cuda4"></a>

### Jittor · ray-gkd-candidate-cuda4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA | 0 | 0 | 0 | 0 | 0 | 1 | Not instrumented |

Software: Swift version not recorded; Jittor/compat None / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: Runner exited before an official node was collected; this receipt does not establish an official pass.

No official node was collected; the failed collection remains visible.

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4.json"
```

Original task launcher: `run_candidate_ray_gkd_cuda4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-cuda4-l2"></a>

### Jittor · ray-gkd-candidate-cuda4-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-l2.json"
```

Original task launcher: `run_candidate_ray_gkd_cuda4_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-cuda4-v2"></a>

### Jittor · ray-gkd-candidate-cuda4-v2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/candidate-cuda4-v2.json"
```

Original task launcher: `run_candidate_ray_gkd_cuda4_v2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-scheduler-cpu3"></a>

### Jittor · ray-gkd-candidate-scheduler-cpu3

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --output "$EVIDENCE/ray-gkd/candidate-scheduler-cpu3.json"
```

Original task launcher: `run_candidate_ray_gkd_scheduler_cpu3.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-candidate-topk-cpu4"></a>

### Jittor · ray-gkd-candidate-topk-cpu4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/candidate-topk-cpu4.json"
```

Original task launcher: `run_candidate_teacher_topk_cpu4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-assemble-cpu"></a>

### Independent PyTorch · ray-gkd-oracle-assemble-cpu

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_megatron_assemble_teacher_outputs_api_topk_rolls_labels' --output "$EVIDENCE/ray-gkd/oracle-assemble-cpu.json"
```

Original task launcher: `run_oracle_ray_gkd_assemble_cpu.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-build-cuda"></a>

### Independent PyTorch · ray-gkd-oracle-build-cuda

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_build_per_sample_teacher_output_uses_raw_input_length' --output "$EVIDENCE/ray-gkd/oracle-build-cuda.json"
```

Original task launcher: `run_oracle_ray_gkd_build_cuda.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-cpu5"></a>

### Independent PyTorch · ray-gkd-oracle-cpu5

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 5 | 4 | 1 | 0 | 0 | 1 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: One original padding-free collation assertion failed; four other nodes passed.

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_concat_and_offbyone_pad' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_offbyone_single_token' --node 'tests/megatron/test_ray_gkd.py::test_collate_padding_free_drops_empty_placeholder' --node 'tests/megatron/test_ray_gkd.py::test_collate_non_padding_free_stacks_on_batch_dim' --node 'tests/megatron/test_ray_gkd.py::test_collate_opsd_keeps_teacher_length_not_student_target' --output "$EVIDENCE/ray-gkd/oracle-cpu5.json"
```

Original task launcher: `run_oracle_ray_gkd_cpu5.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-cuda4"></a>

### Independent PyTorch · ray-gkd-oracle-cuda4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4.json"
```

Original task launcher: `run_oracle_ray_gkd_cuda4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-cuda4-l2"></a>

### Independent PyTorch · ray-gkd-oracle-cuda4-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_aligns_by_mask_across_lengths' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_opsd_count_mismatch_raises' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_uses_student_labels' --node 'tests/megatron/test_ray_gkd.py::test_extract_active_non_opsd_full_logits' --output "$EVIDENCE/ray-gkd/oracle-cuda4-l2.json"
```

Original task launcher: `run_oracle_ray_gkd_cuda4_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-scheduler-cpu4"></a>

### Independent PyTorch · ray-gkd-oracle-scheduler-cpu4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 3 | 1 | 0 | 0 | 1 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: One original scheduler node failed importing Message from the recorded Swift protocol.

Complete collected official node IDs:

- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)
- [`tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_ray_gkd.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_initializes_scheduler' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_none_when_not_configured' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_prepare_multi_turn_unknown_scheduler_raises' --node 'tests/megatron/test_ray_gkd.py::test_ray_gkd_generate_uses_multi_turn_scheduler' --output "$EVIDENCE/ray-gkd/oracle-scheduler-cpu4.json"
```

Original task launcher: `run_oracle_ray_gkd_scheduler_cpu4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-ray-gkd-oracle-topk-cpu4"></a>

### Independent PyTorch · ray-gkd-oracle-topk-cpu4

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cpu --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset' --node 'tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets' --output "$EVIDENCE/ray-gkd/oracle-topk-cpu4.json"
```

Original task launcher: `run_oracle_teacher_topk_cpu4.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlhf-loss-candidate"></a>

### Jittor · rlhf-loss-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate.json"
```

Original task launcher: `run_candidate_rlhf_loss.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlhf-loss-candidate-l2"></a>

### Jittor · rlhf-loss-candidate-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/candidate-l2.json"
```

Original task launcher: `run_candidate_rlhf_loss_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlhf-loss-oracle"></a>

### Independent PyTorch · rlhf-loss-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle.json"
```

Original task launcher: `run_oracle_rlhf_loss.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlhf-loss-oracle-l2"></a>

### Independent PyTorch · rlhf-loss-oracle-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax' --output "$EVIDENCE/rlhf-loss/oracle-l2.json"
```

Original task launcher: `run_oracle_rlhf_loss_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlhf-loss-oracle-placement"></a>

### Independent PyTorch · rlhf-loss-oracle-placement

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)
- [`tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_rlhf_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[mean-dtype1]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype0]' --node 'tests/test_align/test_rlhf_loss.py::test_sequence_parallel_selective_log_softmax[sum-dtype1]' --output "$EVIDENCE/rlhf-loss/oracle-placement.json"
```

Original task launcher: `run_oracle_rlhf_loss_placement.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlsd-candidate"></a>

### Jittor · rlsd-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate.json"
```

Original task launcher: `run_candidate_rlsd.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlsd-candidate-l2"></a>

### Jittor · rlsd-candidate-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/candidate-l2.json"
```

Original task launcher: `run_candidate_rlsd_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlsd-oracle"></a>

### Independent PyTorch · rlsd-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle.json"
```

Original task launcher: `run_oracle_rlsd.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-rlsd-oracle-l2"></a>

### Independent PyTorch · rlsd-oracle-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 7 | 7 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_rlsd_reweight.py::test_matches_reference_full_rlsd`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_matches_reference_mixed_lambda`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_lambda_zero_is_plain_broadcast`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_clip_bounds_respected`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_sign_flip_for_negative_advantage`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_negative_only_leaves_positive_sequences_untouched`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)
- [`tests/train/test_rlsd_reweight.py::test_no_grad_flows_through_reweight`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_rlsd_reweight.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_rlsd_reweight.py' --output "$EVIDENCE/rlsd/oracle-l2.json"
```

Original task launcher: `run_oracle_rlsd_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-candidate"></a>

### Jittor · sdar-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate.json"
```

Original task launcher: `run_candidate_sdar.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-candidate-l2"></a>

### Jittor · sdar-candidate-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 8 | 1 | 0 | 0 | 1 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Failure boundary: Original student-gradient assertion failed: student_lp.grad was None; later corrected run is separately retained.

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2.json"
```

Original task launcher: `run_candidate_sdar_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-candidate-l2-v2"></a>

### Jittor · sdar-candidate-l2-v2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/candidate-l2-v2.json"
```

Original task launcher: `run_candidate_sdar_l2_v2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-oracle"></a>

### Independent PyTorch · sdar-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle.json"
```

Original task launcher: `run_oracle_sdar.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-oracle-l2"></a>

### Independent PyTorch · sdar-oracle-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2.json"
```

Original task launcher: `run_oracle_sdar_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-sdar-oracle-l2-v2"></a>

### Independent PyTorch · sdar-oracle-l2-v2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 9 | 9 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_grad_only_through_student`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/train/test_sdar_loss.py' --output "$EVIDENCE/sdar/oracle-l2-v2.json"
```

Original task launcher: `run_oracle_sdar_l2_v2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-teacher-advantage-candidate"></a>

### Jittor · teacher-advantage-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/candidate.json"
```

Original task launcher: `run_candidate_teacher_advantage.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-teacher-advantage-oracle"></a>

### Independent PyTorch · teacher-advantage-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle.json"
```

Original task launcher: `run_oracle_teacher_advantage.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-teacher-advantage-oracle-l2"></a>

### Independent PyTorch · teacher-advantage-oracle-l2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_helpers_ignore_nonfinite_padding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)
- [`tests/utils/test_teacher_advantage.py::TestTeacherAdvantageMasking::test_teacher_kl_masks_padding_before_exp`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_teacher_advantage.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/utils/test_teacher_advantage.py' --output "$EVIDENCE/teacher-advantage/oracle-l2.json"
```

Original task launcher: `run_oracle_teacher_advantage_l2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-candidate"></a>

### Jittor · transformers-engine-candidate

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Failure boundary: Collection failed while resolving the Qwen model through ModelScope; no original node executed.

No official node was collected; the failed collection remains visible.

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate.json"
```

Original task launcher: `run_candidate_transformers_engine.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-candidate-v2"></a>

### Jittor · transformers-engine-candidate-v2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Failure boundary: Collection failed while resolving the Qwen model through ModelScope; no original node executed.

No official node was collected; the failed collection remains visible.

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v2.json"
```

Original task launcher: `run_candidate_transformers_engine_v2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-candidate-v3"></a>

### Jittor · transformers-engine-candidate-v3

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 0 | 0 | 0 | 0 | 1 | 2 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Failure boundary: Collection failed while resolving the Qwen model through ModelScope; no original node executed.

No official node was collected; the failed collection remains visible.

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v3.json"
```

Original task launcher: `run_candidate_transformers_engine_v3.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-candidate-v5"></a>

### Jittor · transformers-engine-candidate-v5

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); [Jittor core source](https://github.com/King-Wood-Shen/jittor/commit/507742d6c03fcad9a8609d078811dc5c4f7eea00).

Complete collected official node IDs:

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER/run_official_with_qwen_child_observer.py" --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

Original task launcher: `run_candidate_transformers_engine_v5.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Repository reproduction entry (different from the unpublished wrapper; resolver/observer behavior is not reproduced):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/candidate-v5.json"
```

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-oracle"></a>

### Independent PyTorch · transformers-engine-oracle

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle.json"
```

Original task launcher: `run_oracle_transformers_engine.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-transformers-engine-oracle-placement-v2"></a>

### Independent PyTorch · transformers-engine-oracle-placement-v2

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/infer/test_transformers_engine.py::test_batch_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_stream_infer`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)
- [`tests/infer/test_transformers_engine.py::test_single_infer_with_system`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/infer/test_transformers_engine.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" tools/run_upstream_tests.py --backend torch --device cuda --node 'tests/infer/test_transformers_engine.py' --output "$EVIDENCE/transformers-engine/oracle-placement-v2.json"
```

Original task launcher: `run_oracle_transformers_engine_placement_v2.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter/output/wrapper roots represented by variables; shell stdout redirection omitted.

Run boundary: Original official pytest only; companion numerical/performance audits are separate. A passing node is not automatically accepted at all L1-L4 levels.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-gptq-native-original"></a>

### Independent PyTorch · gptq-native-original

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA CUDA, one GPU | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/llm/test_template.py::TestTemplate::test_template`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$ORACLE_PY -m pytest -q -s -p gptq_template_native_resolver "$SWIFT/tests/llm/test_template.py::TestTemplate::test_template" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `task-local GPU wrapper (unpublished)`. Task-local launcher is not included in this public repository.

Command provenance: Original unchanged pytest assertion passed through a private exact-model resolver; interpreter and output paths are withheld.

Run boundary: Independent native CUDA official original for the exact pinned Qwen2.5-3B GPTQ model; candidate L1 is separate and L2/L4 remain open.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-gptq-jittor-original"></a>

### Jittor · gptq-jittor-original

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA CUDA, one GPU | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

[Reviewed Jittor source repair](https://github.com/King-Wood-Shen/jittor/commit/700275e2933608dc3da6fbd6bbee648c4baf5a1d).

Exact public Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4 revision d7fdadddc1f49d915647a33696a10023602b528e; 252 quantized layers, 74 parameters and 1117 buffers were traced on CUDA. All four official replies matched the independent native original and five framework-fallback checks stayed zero. Optional AutoGPTQ compiled CUDA kernels were unavailable; numerical logits L2 and synchronized L4 remain pending.

Complete collected official node IDs:

- [`tests/llm/test_template.py::TestTemplate::test_template`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_template.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$CANDIDATE_PY -m pytest -q -s -p gptq_template_candidate_resolver "$SWIFT/tests/llm/test_template.py::TestTemplate::test_template" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `task-local GPU wrapper (unpublished)`. Task-local launcher is not included in this public repository.

Command provenance: Original unchanged pytest assertion passed on the delivered personal Jittor source repair; interpreter, asset resolver and output paths are withheld.

Run boundary: L1 for this one original: 252 quantized CUDA layers, all 74 parameters and 1117 buffers on cuda:0, four replies matched the independent native original, and five fallback checks stayed zero. Numerical logits L2 and synchronized L4 remain open.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-find-sub-module-no-build-failure"></a>

### Jittor · c-find-sub-module-no-build-failure

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 0 | 0 | 0 | 0 | 0 | 1 | Not instrumented |

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Failure boundary: The first no-build Jittor attempt raised BuildNotAllowed before collecting the official node; the later CPU retest is recorded separately.

No official node was collected; the failed collection remains visible.

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node "tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module" --output "$EVIDENCE/find-sub-module-no-build/official.json"
```

Original task launcher: `run_missing_jittor_no_build.sh`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter and output roots represented by variables; exited before official node collection.

Run boundary: Failed pre-collection attempt retained; zero selected nodes and zero coverage credit.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-find-sub-module-native-cpu"></a>

### Independent PyTorch · c-find-sub-module-native-cpu

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py)

Original command cannot be independently recovered from the retained runner.

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: original CLI not independently recoverable from the retained native receipt.

Run boundary: Independent native original CPU assertion; matching pinned StructBERT checkpoint. Original CLI and launcher cannot be independently recovered from the retained receipt.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-find-sub-module-jittor-cpu"></a>

### Jittor · c-find-sub-module-jittor-cpu

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CPU · x86_64 / x86_64 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_torch_utils.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" tools/run_upstream_tests.py --backend jittor --device cpu --node "tests/utils/test_torch_utils.py::TestTorchUtils::test_find_sub_module" --output "$EVIDENCE/find-sub-module-cpu/official.json"
```

Original task launcher: `run_official_cpu_compute_gpu_alloc_20261206.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: original CLI arguments with private interpreter and output roots represented by variables.

Run boundary: Original official CPU assertion only. Same pinned StructBERT model and checkpoint on both sides; Jittor model parameters observed on CPU. GPU allocation for the candidate is not CUDA computation. No independent numerical L2 or performance L4 claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-topk4-torch-cuda-20261208"></a>

### Independent PyTorch · c-topk4-torch-cuda-20261208

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
PYTHONPATH="$PWD/tools" C_GPU_PLACEMENT_TRACE="$EVIDENCE/trace.jsonl" "$PY" tools/unit_topk4_cuda/run_gpu_fixture.py --backend torch --output "$EVIDENCE/official.json"
```

Original task launcher: `tools/unit_topk4_cuda/run_gpu_fixture.py`. Task-local launcher is not included in this public repository.

Command provenance: Published device fixture; controlled backend environment and output directory supplied by caller..

Run boundary: CUDA output-device configuration: unchanged original test file/assertions, helper device argument CPU -> CUDA. Helper assembles on CPU then transfers outputs to CUDA; not GPU-only assembly or a performance claim. L1/L2 passed; L3/L4 not applicable.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-topk4-jittor-cuda-20261208"></a>

### Jittor · c-topk4-jittor-cuda-20261208

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_single_sample`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestPacked::test_two_samples`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_no_offset`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)
- [`tests/utils/test_assemble_teacher_topk_logprobs.py::TestNonPacked::test_with_offsets`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_assemble_teacher_topk_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
PYTHONPATH="$PWD/tools" C_GPU_PLACEMENT_TRACE="$EVIDENCE/trace.jsonl" "$PY" tools/unit_topk4_cuda/run_gpu_fixture.py --backend jittor --output "$EVIDENCE/official.json"
```

Original task launcher: `tools/unit_topk4_cuda/run_gpu_fixture.py`. Task-local launcher is not included in this public repository.

Command provenance: Published device fixture; controlled backend environment and output directory supplied by caller..

Run boundary: CUDA output-device configuration: unchanged original test file/assertions, helper device argument CPU -> CUDA. Helper assembles on CPU then transfers outputs to CUDA; not GPU-only assembly or a performance claim. L1/L2 passed; L3/L4 not applicable.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-swift-forward4-shared-init-torch-cuda-20261208"></a>

### Independent PyTorch · c-swift-forward4-shared-init-torch-cuda-20261208

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
PYTHONPATH="$PWD/tools:$PYTHONPATH" C_GPU_SHARED_INITIALIZATION_MODE=capture C_GPU_SHARED_INITIALIZATION_DIR="$SHARED_INIT" C_GPU_PLACEMENT_TRACE="$EVIDENCE/$CASE-placement.jsonl" "$PY" tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py --backend torch --node "tests/tuners/test_swift_base.py::TestSwift::$CASE" --output "$EVIDENCE/$CASE-official.json"
```

Original task launcher: `tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py`. Task-local launcher is not included in this public repository.

Command provenance: Published fixture; invoke once per listed node in a fresh process with fixed backend environment and immutable shared initialization. Tool path normalized to the public repository..

Run boundary: Explicit CUDA placement and shared native trainable initialization preserve original source/model/precision/algorithm/assertions. Four L1/L2 passes: 24 operand pairs, rtol1e-5/atol1e-8, maxabs7.152557373046875e-7, candidate fallback zero. No RNG-sequence identity, default-pin, L3 or L4 claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-swift-forward4-shared-init-jittor-cuda-20261208"></a>

### Jittor · c-swift-forward4-shared-init-jittor-cuda-20261208

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_lora_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_prompt_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_restuner_forward`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)
- [`tests/tuners/test_swift_base.py::TestSwift::test_swift_side_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/tuners/test_swift_base.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
PYTHONPATH="$PWD/tools:$PYTHONPATH" C_GPU_SHARED_INITIALIZATION_MODE=replay C_GPU_SHARED_INITIALIZATION_DIR="$SHARED_INIT" C_GPU_PLACEMENT_TRACE="$EVIDENCE/$CASE-placement.jsonl" "$PY" tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py --backend jittor --node "tests/tuners/test_swift_base.py::TestSwift::$CASE" --output "$EVIDENCE/$CASE-official.json"
```

Original task launcher: `tools/unit_swift_forward4_cuda_l2/run_gpu_fixture.py`. Task-local launcher is not included in this public repository.

Command provenance: Published fixture; invoke once per listed node in a fresh process with fixed backend environment and immutable shared initialization. Tool path normalized to the public repository..

Run boundary: Explicit CUDA placement and shared native trainable initialization preserve original source/model/precision/algorithm/assertions. Four L1/L2 passes: 24 operand pairs, rtol1e-5/atol1e-8, maxabs7.152557373046875e-7, candidate fallback zero. No RNG-sequence identity, default-pin, L3 or L4 claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-math15b-original-torch-20261209"></a>

### Independent PyTorch · a-math15b-original-torch-20261209

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_qwen2_5_math`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen2_5_math" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Actual original pytest arguments with normalized roots. Unpublished task-local setup binds original __main__ imports and resolves SHA-verified immutable model assets. Recorded isolated runtime required..

Run boundary: Original 252416.0: one RTX4090; exact Math1.5B revision, BF16, Transformers4.56.2; original two-template equality and independent Native output parity pass (2x51 input, 2x128 generated tokens). L3/L4 source-inapplicable; no default-pin or internal-logit certification.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-math15b-original-jittor-20261209"></a>

### Jittor · a-math15b-original-jittor-20261209

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_qwen2_5_math`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen2_5_math" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Actual original pytest arguments with normalized roots. Unpublished task-local setup binds original __main__ imports and resolves SHA-verified immutable model assets. Recorded isolated runtime required..

Run boundary: Original 252421.0: one RTX4090; exact Math1.5B revision, BF16, Transformers4.56.2; original two-template equality and independent Native output parity pass (2x51 input, 2x128 generated tokens). L3/L4 source-inapplicable; no default-pin or internal-logit certification.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-sdar-two-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-two-returns-jittor-cuda-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 2 | 2 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_zero_gap_gives_zero_loss" "tests/train/test_sdar_loss.py::test_higher_beta_sharpens_gate" --junitxml="$EVIDENCE/jittor-junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Actual selected original arguments with normalized roots; unpublished read-only return observer and retained frozen input bridge. Recorded isolated CUDA runtime required..

Run boundary: 253395.0: complete3loss/12metric L2 against completed independent Native253361.0 component; Native later launcher preflight failed and remains failed. Inputs exactly match retained oracle; float32 atol=rtol1e-5, maximum absolute error0, fallback0. Old original L1 reused; no new level-count duplication, backward, performance or default-pin certification. See support/evidence/a-sdar-two-return-metrics-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-qwen3-4b-original-torch-20261210"></a>

### Independent PyTorch · a-qwen3-4b-original-torch-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_qwen3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen3" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Actual original pytest arguments with normalized roots. Unpublished task-local setup binds original __main__ imports and resolves SHA-verified immutable model assets. Recorded isolated runtime required..

Run boundary: Original 253416.0: oneRTX4090; exactQwen3-4B revision, BF16, Transformers4.56.2; fouractualcalls and originalSwift/Jinja equality pass. L1 only; allencodedinputs match Native, secondreply wordingdiffers after45generatedtokens. Numerical/taskquality L2 pending, not an automatic numericalfailure. L3/L4 sourceN/A; no defaultpin or visualsupport certification. See support/evidence/a-qwen3-4b-template-l1-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-qwen3-4b-original-jittor-20261210"></a>

### Jittor · a-qwen3-4b-original-jittor-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_qwen3`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/test_align/test_template/test_llm.py::test_qwen3" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Actual original pytest arguments with normalized roots. Unpublished task-local setup binds original __main__ imports and resolves SHA-verified immutable model assets. Recorded isolated runtime required..

Run boundary: Original 253434.0: oneRTX4090; exactQwen3-4B revision, BF16, Transformers4.56.2; fouractualcalls and originalSwift/Jinja equality pass. L1 only; allencodedinputs match Native, secondreply wordingdiffers after45generatedtokens. Numerical/taskquality L2 pending, not an automatic numericalfailure. L3/L4 sourceN/A; no defaultpin or visualsupport certification. See support/evidence/a-qwen3-4b-template-l1-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-sdar-three-returns-torch-cuda-20261210"></a>

### Independent PyTorch · a-sdar-three-returns-torch-cuda-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula" "tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta" "tests/train/test_sdar_loss.py::test_metrics_keys_present" --junitxml="$EVIDENCE/native-junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Original selected pytest arguments with normalized roots; task-local read-only return observer and unchanged retained frozen-input bridge; isolated runtime required..

Run boundary: 253671.0 singleRTX4090; three original cases pass. Missing actual3loss/12metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-three-return-metrics-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-sdar-three-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-three-returns-jittor-cuda-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_metrics_keys_present`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_token_mean_aggregation_formula" "tests/train/test_sdar_loss.py::test_gate_metric_is_sigmoid_beta_delta" "tests/train/test_sdar_loss.py::test_metrics_keys_present" --junitxml="$EVIDENCE/jittor-junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Original selected pytest arguments with normalized roots; task-local read-only return observer and unchanged retained frozen-input bridge; isolated runtime required..

Run boundary: 253671.0 singleRTX4090; three original cases pass. Missing actual3loss/12metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-three-return-metrics-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-sdar-beta-modes-returns-torch-cuda-20261210"></a>

### Independent PyTorch · a-sdar-beta-modes-returns-torch-cuda-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_matches_reference_default_beta" "tests/train/test_sdar_loss.py::test_matches_reference_other_beta" "tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference" --junitxml="$EVIDENCE/native-junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Original selected pytest arguments with normalized roots; task-local read-only return observer and unchanged retained frozen-input bridge; isolated runtime required..

Run boundary: 253799.0 singleRTX4090; three original cases pass. Missing actual5loss/20metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-beta-modes-return-metrics-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-sdar-beta-modes-returns-jittor-cuda-20261210"></a>

### Jittor · a-sdar-beta-modes-returns-jittor-cuda-20261210

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 3 | 3 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sdar_loss.py::test_matches_reference_default_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_matches_reference_other_beta`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)
- [`tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sdar_loss.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p "$LOCAL_WRAPPER" "tests/train/test_sdar_loss.py::test_matches_reference_default_beta" "tests/train/test_sdar_loss.py::test_matches_reference_other_beta" "tests/train/test_sdar_loss.py::test_seq_mean_agg_modes_match_reference" --junitxml="$EVIDENCE/jittor-junit.xml"
```

Original task launcher: Not recoverable. Task-local launcher is not included in this public repository.

Command provenance: Original selected pytest arguments with normalized roots; task-local read-only return observer and unchanged retained frozen-input bridge; isolated runtime required..

Run boundary: 253799.0 singleRTX4090; three original cases pass. Missing actual5loss/20metrics match under existing float32 atol=rtol1e-5, maxabs0, actual retained inputs matched, candidatefallback0. Existing node/level counts unchanged; no new L4 or fullnode/defaultpin certification. See support/evidence/a-sdar-beta-modes-return-metrics-20261210.json.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-b-cls-align-native-original-20261211"></a>

### Independent PyTorch · b-cls-align-native-original-20261211

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -S "$LOCAL_WRAPPER"
```

Original task launcher: `$LOCAL_SLURM_SCRIPT`. Task-local launcher is not included in this public repository.

Command provenance: Normalized actual private entry CLI; wrapper calls unchanged pinned pytest.main. Exact asset routing and read-only metadata/parameter observations require the recorded task environment; no public reproduction command is asserted..

Run boundary: Reused complete original 253452.0 on1RTX4090; no duplicate L1 count. Candidate is unpublished3305/C617. See support/evidence/b-cls-alignment-original-l1-20261211.json for separate scoped L3 composite; numericalL2, resume and default install are not granted.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-b-cls-align-jittor-original-20261211"></a>

### Jittor · b-cls-align-jittor-original-20261211

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_cls.py::test_llm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_cls.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER"
```

Original task launcher: `$LOCAL_SLURM_SCRIPT`. Task-local launcher is not included in this public repository.

Command provenance: Normalized actual private entry CLI; wrapper calls unchanged pinned pytest.main. Exact asset routing and read-only metadata/parameter observations require the recorded task environment; no public reproduction command is asserted..

Run boundary: Reused complete original 254195.2 on1RTX4090; no duplicate L1 count. Candidate is unpublished3305/C617. See support/evidence/b-cls-alignment-original-l1-20261211.json for separate scoped L3 composite; numericalL2, resume and default install are not granted.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-pt-original-matched-l2-258905"></a>

### Jittor · c-pt-original-matched-l2-258905

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_pretrain_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p lora_sft_minimal_exact_assets_20261209 -p matched_training_trace "$UPSTREAM/tests/train/test_pt.py::test_pretrain_minimal" --junitxml="$EVIDENCE/PT-junit.xml"
```

Original task launcher: `release-route-gpu.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact archived pytest CLI retained with private interpreter/source/evidence roots represented by variables. Existing generic public runner pins the older core recipe and is not certified for this new runtime binding; it does not reproduce private matched-training/exact-assets collectors. No public reproduction command for this acceptance is currently certified..

Run boundary: Step 258905.3, one RTX 4090, cuda:0, dirty source 702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208. Complete unchanged official call and two matched training/optimizer updates pass independent numerical L2 and raw-array L3 audit; L4 is source-inapplicable. Existing L1 and L3 counts are not duplicated; only L2 gains this node. Original JUnit does not separately encode setup/teardown phases. No default-installation, full-library or performance claim. Raw archive SHA256 25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3; 248 manifest files verified. Historical independent Native references remain unchanged. Tested_GPU_bundle=702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208; release_candidate_bundle=0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae. The published core_commit binds release_candidate0be through the recorded existing-disabled0 AST equivalence; Job258905 executed702, not0be. The only additional change is a CPU test fixture with unchanged assertions.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-sft-original-matched-l2-258905"></a>

### Jittor · c-sft-original-matched-l2-258905

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_lora_sft_minimal`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -m pytest -q -s -p lora_sft_minimal_exact_assets_20261209 -p matched_training_trace -p sft_inference_capture "$UPSTREAM/tests/train/test_sft.py::test_lora_sft_minimal" --junitxml="$EVIDENCE/SFT-junit.xml"
```

Original task launcher: `release-route-gpu.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact archived pytest CLI retained with private interpreter/source/evidence roots represented by variables. Existing generic public runner pins the older core recipe and is not certified for this new runtime binding; it does not reproduce private matched-training/exact-assets collectors. No public reproduction command for this acceptance is currently certified..

Run boundary: Step 258905.4, one RTX 4090, cuda:0, dirty source 702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208. Complete unchanged official call and two matched training/optimizer updates pass independent numerical L2 and raw-array L3 audit; all 12 actual prefill/decode calls pass. L4 is source-inapplicable. Existing L1 and L3 counts are not duplicated; only L2 gains this node. Original JUnit does not separately encode setup/teardown phases. No default-installation, full-library or performance claim. Raw archive SHA256 25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3; 248 manifest files verified. Historical independent Native references remain unchanged. Tested_GPU_bundle=702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208; release_candidate_bundle=0be95b8f41cbafc5fed999cb5fc7e452f069267ccccf0d17c368e8c5be8793ae. The published core_commit binds release_candidate0be through the recorded existing-disabled0 AST equivalence; Job258905 executed702, not0be. The only additional change is a CPU test fixture with unchanged assertions.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-f-omni-audio-native-260902"></a>

### Independent PyTorch · f-omni-audio-native-260902

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" "$LOCAL_WRAPPER"
```

Original task launcher: `run_qwen2p5_omni_audio_native_exact_shared_deps_v2.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact private Slurm launcher invoked this task-local Python wrapper; wrapper used pytest.main -q -s with unchanged pinned official node and JUnit output. Private interpreter/source/evidence roots are represented by variables. The unpublished wrapper and media fixture are required; this redacted command is not a certified public reproduction command..

Run boundary: Independent native original L1: numeric Slurm Step 260902.0, one RTX 4090. Original 128-token audio test passed 1/1 with unchanged response == response2. Native and Jittor executions are distinct. Peak allocated memory 22422848000 bytes. Isolated qwen-omni-utils 0.0.9 dependency; no Jittor acceptance credit from this native reference.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-f-omni-audio-jittor-261041"></a>

### Jittor · f-omni-audio-jittor-261041

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift version not recorded; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_audio.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_audio.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" "$LOCAL_WRAPPER"
```

Original task launcher: `run_qwen2p5_omni_audio_jittor_transpose_fix.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact private Slurm launcher invoked this task-local Python wrapper; wrapper used pytest.main -q -s with unchanged pinned official node and JUnit output. Private interpreter/source/evidence roots are represented by variables. The unpublished wrapper and media fixture are required; this redacted command is not a certified public reproduction command..

Run boundary: Jittor original L2: numeric Slurm Step 261041.0, one RTX 4090. Original 128-token audio test passed 1/1 with unchanged response == response2. Native and Jittor executions are distinct. Peak allocated memory 22416923136 bytes. Task-private one-operation audio-pool transpose compatibility fix; earlier 260927.0 host-memory/shape failure retained privately. This certifies only the exact source, asset, input and runtime. L3 training and L4 performance are inapplicable to this original assertion; no default-installation or full-library claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-streaming4-native-nccl2-261025"></a>

### Independent PyTorch · c-streaming4-native-nccl2-261025

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
timeout --signal=TERM --kill-after=30s 300s srun --job-name=c-streaming4-native-nccl2 --nodes=1 --ntasks=2 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --kill-on-bad-exit=1 --output="$EVIDENCE/native-rank-%t.log" "$ORACLE_PY" "$LOCAL_WRAPPER/run_streaming_rank.py"
```

Original task launcher: `streaming2rank.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact archived Slurm/rank entry retained with private path roots represented by variables. The unpublished rank wrapper invokes pytest.main on the unchanged original TestStreamingDatasetMultiTeacherRouting class with -q -ra -s -p c_streaming_nccl_observer and rank-local JUnit. The candidate first performs stdlib raw device preflight via -I -S, then executes the original runner. No public reproduction command is certified..

Run boundary: Step 261025.1; two ranks on two distinct physical RTX4090 GPUs, each visible as cuda:0. Four unique original nodes;4passed/40original barriers per rank (8,8,8,16), not8unique nodes. Native261025.1 is reused without rerun. Candidate262370.1 has zero fallback, exact per-rank NO_BUILD caches, CUDA int32[1] barrier markers with actual post-sync sum[1], original-source hashes and unchanged assertions. L1 functional NCCL/original assertions only; no additional numerical L2, training L3 or performance L4. Candidate CUDA12.2/NCCL2.18.3; Native Torch2.11.0+cu130/NCCL2.28.9. Bounded Socket path: NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1, NCCL_SHM_DISABLE=1; no default SHM or full-library support claim. Candidate entry uses supported JT_MPI=0, Slurm allow-task-sharing, a private project cwd/root and unmodified find_spec(vllm)==None. No core source change; core bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721. Archive05cfe54eae7fc27f6d786502c25e51b91df2144a7ea2ee1da09b8da2100559df;42files verified. Historical failures and CPU63 passes remain; move these4 existing accepted IDs from host to CUDA without increasing unique coverage.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-c-streaming4-candidate-nccl2-262370"></a>

### Jittor · c-streaming4-candidate-nccl2-262370

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 4 | 4 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_fetch_by_routing`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_injected_tags_route_correctly`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_interleave_preserves_per_dataset_tags`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)
- [`tests/utils/test_multi_teacher.py::TestStreamingDatasetMultiTeacherRouting::test_streaming_routing_matches_non_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/utils/test_multi_teacher.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
timeout --signal=TERM --kill-after=30s 480s srun --job-name=c-streaming4-jittor-nccl2 --nodes=1 --ntasks=2 --cpus-per-task=4 --gpus-per-task=1 --gpu-bind=single:1 --gres-flags=allow-task-sharing --kill-on-bad-exit=1 --output="$EVIDENCE/candidate-rank-%t.log" "$CANDIDATE_PY" -I -S "$LOCAL_WRAPPER/raw_rank_preflight.py"
```

Original task launcher: `streaming2rank.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Exact archived Slurm/rank entry retained with private path roots represented by variables. The unpublished rank wrapper invokes pytest.main on the unchanged original TestStreamingDatasetMultiTeacherRouting class with -q -ra -s -p c_streaming_nccl_observer and rank-local JUnit. The candidate first performs stdlib raw device preflight via -I -S, then executes the original runner. No public reproduction command is certified..

Run boundary: Step 262370.1; two ranks on two distinct physical RTX4090 GPUs, each visible as cuda:0. Four unique original nodes;4passed/40original barriers per rank (8,8,8,16), not8unique nodes. Native261025.1 is reused without rerun. Candidate262370.1 has zero fallback, exact per-rank NO_BUILD caches, CUDA int32[1] barrier markers with actual post-sync sum[1], original-source hashes and unchanged assertions. L1 functional NCCL/original assertions only; no additional numerical L2, training L3 or performance L4. Candidate CUDA12.2/NCCL2.18.3; Native Torch2.11.0+cu130/NCCL2.28.9. Bounded Socket path: NCCL_P2P_DISABLE=1, NCCL_IB_DISABLE=1, NCCL_SHM_DISABLE=1; no default SHM or full-library support claim. Candidate entry uses supported JT_MPI=0, Slurm allow-task-sharing, a private project cwd/root and unmodified find_spec(vllm)==None. No core source change; core bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721. Archive05cfe54eae7fc27f6d786502c25e51b91df2144a7ea2ee1da09b8da2100559df;42files verified. Historical failures and CPU63 passes remain; move these4 existing accepted IDs from host to CUDA without increasing unique coverage.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-e-ernie-jittor-original-262373"></a>

### Jittor · e-ernie-jittor-original-262373

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_ernie`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
timeout --signal=TERM --kill-after=15s 25m "$CANDIDATE_PY" "$E_PRIVATE/ernie_jittor_candidate.py" --output "$EVIDENCE/official.json"
```

Original task launcher: `ernie_jittor_candidate.py`. Task-local launcher is not included in this public repository.

Command provenance: Original ff512877 pytest node and assertion on one RTX 4090; exact-ID 13-file model resolver and fixed 4b92 runtime. Private wrapper and raw logs are retained outside the repository..

Run boundary: Job/Step 262373/262373.0 on cscg-qh04, one physical RTX 4090 GPU-3c43713b-3ee9-956f-d6cd-95e55d2cdfea (physical1, cgroup-visible0), original one-case JUnit passed, Jittor CUDA fallback 0, sampled peak 1584 MiB, terminal Job and Step COMPLETED 0:0. Independent native original Step248023.0 passed on the same physical GPU; original Swift/Jinja response-equality assertion is the source-required functional comparison. No independent numerical L2 or speed claim. Detailed scope and preserved first failure: [中文证据](../support/evidence/e-ernie-official-cuda-20261214.md) / [English evidence](../support/evidence/e-ernie-official-cuda-20261214.en.md).

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-nemotron-supported-profile-original-262933"></a>

### Jittor · a-nemotron-supported-profile-original-262933

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat None / None, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/llm/test_custom.py::TestCustom::test_custom_model`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/llm/test_custom.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -s -B -m pytest -q --rootdir="$SWIFT_SOURCE" -p no:cacheprovider -p nemo_supported_official_pytest_v4_20261214 "$SWIFT_SOURCE/tests/llm/test_custom.py::TestCustom::test_custom_model" --junitxml="$EVIDENCE/official/junit.xml"
```

Original task launcher: `run_nemo_supported_official_v4_20261214.sh`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with exact checkpoint resolver and readonly model/input/device metadata plugin; public torch_sdpa profile. Raw private launcher and evidence are retained..

Run boundary: Step262933.0 on qh07,oneRTX4090,COMPLETED0:0. Original default/Jinja max_tokens512 assertion passes. Same-allocation L4 uses2warmups/5measurements perpath:latency ratios2.239344938/2.245033817<=3;peak ratios0.999135975<=2,all replies match Native.324FP16 CUDA parameters and6original build metadata files perCandidate process verified,fallback0. Existing last-position[1,256000]bounded-prefill L2 is reused,not recollected. Source1753 broadQA is not allgreen;no default installation/Core-main certification or whole-node publication claim.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-embedding-original-torch-20261216"></a>

### Independent PyTorch · a-embedding-original-torch-20261216

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_embedding.py::test_embedding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_embedding_native_original_20261215 "$SOURCE/tests/train/test_embedding.py::test_embedding" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_embedding_native_original_20261215.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Actual original pytest arguments with normalized roots; task-local SHA-verified asset resolver and read-only training/checkpoint observer; isolated recorded runtime required..

Run boundary: Original267216.0: oneRTX4090; Native-only full437microsteps/110updates/22checkpoint readbacks,392optimizer counters exact at each save, actualBF16Flash forward/backward. Candidate original,L2/L4 pending; no default-runtime or whole-node credit.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-embedding-original-jittor-20261216"></a>

### Jittor · a-embedding-original-jittor-20261216

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_embedding.py::test_embedding`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_embedding.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_embedding_candidate_original_v3_20261216 "$SOURCE/tests/train/test_embedding.py::test_embedding" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_embedding_candidate_original_v3_20261216.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Actual unchanged original pytest with SHA-frozen assets and readonly checkpoint/physicalCUDA observer; pristine public cuda9896a644 but isolated task-local bootstrap,not a default-installation claim..

Run boundary: Original269015.0 on qh17/oneRTX4090 completes437microsteps,110updates,22fully-read checkpoints and all392optimizer counters at every original save;392FP32 adapter tensors change everycheckpoint,realBF16Flash forward/backward,fallback0. Native267216.0 reused. L1/L3only;L2/L4 remain open. Cold timing/allocator peaks are scheduling-only;existing one-thread DataLoader warning retained. Public source9896a644;no production patch or whole-node/default-installation credit.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-a-modernbert-original-jittor-20261216"></a>

### Jittor · a-modernbert-original-jittor-20261216

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / None, torch API None; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_cls.py::test_bert`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_cls.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$CANDIDATE_PY" -s -B -m pytest -q -s --rootdir="$SOURCE" -p no:cacheprovider -p observe_modernbert_candidate_original_v7_20261216 "$SOURCE/tests/train/test_cls.py::test_bert" --junitxml="$EVIDENCE/junit.xml"
```

Original task launcher: `run_modernbert_candidate_original_v7_20261216.sbatch`. Task-local launcher is not included in this public repository.

Command provenance: Actual original invocation with isolated runtime and read-only evidence observer. CUDA 9896a644 plus the linked bundled FlashAttention publication patch..

Run boundary: 269473.0, one RTX 4090. Original SDPA training and inference complete, 990 microsteps, 248 Trainer updates, five checkpoint readbacks and 20 CUDA inference samples, framework fallback zero. Native263929.0 reused. L1/L3 only.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-pt-mllm-native-20261223"></a>

### Independent PyTorch · astra3-pt-mllm-native-20261223

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_pt.py::test_mllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_pt.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

Original task launcher: `astra3-pt40full513 single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: The exact original official pytest node passed end-to-end on the original ff512877 test source. Native PyTorch 2.11.0+cu130; the single-GPU wrapper only records public fields and resolves the exact cached model and datasets..

Run boundary: Full exact original pytest node; original source and assertions unchanged.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-qwen-vl-native-20261223"></a>

### Independent PyTorch · astra3-qwen-vl-native-20261223

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

Original task launcher: `astra3-qvfontn single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: The exact original official pytest node passed end-to-end on the original ff512877 test source. Native PyTorch 2.11.0+cu130; the single-GPU wrapper only records public fields and resolves the exact cached model and datasets..

Run boundary: Full exact original pytest node; original source and assertions unchanged.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-streaming16-reused-train-20261223"></a>

### Independent PyTorch · astra3-streaming16-reused-train-20261223

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_mllm_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$ORACLE_PY" -uB "$LOCAL_WRAPPER/run.py"
```

Original task launcher: `astra3-stream16verify single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: The original pytest body passed on the exact ff512877 test source. This staged check reused the verified checkpoint-16 produced by the same test in a prior single-GPU run, then ran the unchanged upstream InferArguments/infer_main statement inside pytest; the full node was not retrained in this second process..

Run boundary: Staged validation: the same official node’s 16-step training and merge were completed and verified in the earlier single-GPU phase. This pytest hook reused that checkpoint-16, then ran the unchanged official test body’s complete infer_main call and passed. This is not an uninterrupted training-to-inference run in one process.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-dataset-vllm-origin-native-20261226"></a>

### Independent PyTorch · astra3-dataset-vllm-origin-native-20261226

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_dataset.py::test_vllm_origin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm_origin.py" --out "$WORK/native"
```

Original task launcher: `astra3 dataset vllm_origin single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: 306504.0 on qh04, one RTX 4090. Native PyTorch functional control. All 1,000 requests returned nonempty choices. The private InferRequest copy accepts dataset routing metadata and omits it from the wire payload (branch commit 46b0851). Official tests, inputs, assertions and thresholds were unchanged. No Jittor or numerical credit..

Run boundary: 306504.0 on qh04, one RTX 4090. Native PyTorch functional control. All 1,000 requests returned nonempty choices. The private InferRequest copy accepts dataset routing metadata and omits it from the wire payload (branch commit 46b0851). Official tests, inputs, assertions and thresholds were unchanged. No Jittor or numerical credit.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-dataset-vllm-native-20261226"></a>

### Independent PyTorch · astra3-dataset-vllm-native-20261226

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_dataset.py::test_vllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm.py" --out "$WORK/native"
```

Original task launcher: `astra3 dataset vllm single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: 306505.0 on qh06, one RTX 4090. Native PyTorch functional control. All 1,000 requests returned nonempty choices. The private InferRequest copy accepts dataset routing metadata and omits it from the wire payload (branch commit 46b0851). Official tests, inputs, assertions and thresholds were unchanged. No Jittor or numerical credit..

Run boundary: 306505.0 on qh06, one RTX 4090. Native PyTorch functional control. All 1,000 requests returned nonempty choices. The private InferRequest copy accepts dataset routing metadata and omits it from the wire payload (branch commit 46b0851). Official tests, inputs, assertions and thresholds were unchanged. No Jittor or numerical credit.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-freeze-lora-aligner-native-20261224"></a>

### Independent PyTorch · astra3-freeze-lora-aligner-native-20261224

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_freeze.py::test_lora_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$M/run.py"
```

Original task launcher: `astra3 freeze-align-native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 299815.0 on qh04 used one RTX 4090. The test requested devices 0,1 and the allocation guard kept only device 0 visible. Qwen2-VL-7B-Instruct (ddf2be4), Transformers 5.13.0, LoRA on the aligner with both backbones frozen. Five steps on 38 training and two validation examples. Peak sampled memory was 23,788 MiB. Native control only. Jittor acceptance remains open. SHA-256 (adapter) 3487f9b039344c84f6e86e8bef2946ab0e2252c98469e09e8d6159d4612c6283.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-qwen25vl-image-native-20261226"></a>

### Independent PyTorch · astra3-qwen25vl-image-native-20261226

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$D/env/bin/python" -B -u "$R/runner/run.py"
```

Original task launcher: `astra3 Qwen2.5-VL native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 306934.0 on cscg-qh04, one RTX 4090. Qwen2.5-VL-3B-Instruct, vLLM 0.7.3 and Transformers 4.49.0. The full 64-token output passed the original text assertion. The earlier native failure at 306511.0 is retained. Pre-expansion input IDs matched and generated IDs diverged at token three. Native control only. Jittor and numerical alignment remain open. SHA-256 (JUnit) 8528c793b104862cb50fc582a7817669c18f5e628e330e53d038c4a20965757c.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-qwen25vl-video-native-20261226"></a>

### Independent PyTorch · astra3-qwen25vl-video-native-20261226

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_vl_video`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$D/env/bin/python" -B -u "$R/runner/run.py"
```

Original task launcher: `astra3 Qwen2.5-VL native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 307014.0 on cscg-qh04, one RTX 4090. Qwen2.5-VL-3B-Instruct, vLLM 0.7.3 and Transformers 4.49.0. The full 64-token output passed the original text assertion. The original video URL resolved to an offline copy with 18 frames decoded. The context-length warning concerned worst-case profiling. The request used 2,716 input tokens. NCCL warned during cleanup. Native control only. Jittor and numerical alignment remain open. SHA-256 (JUnit) 1b2cc6fa9e7de7637596557cc5d52b3960fe966d2696d060d387be2276028db4.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-lmdeploy-dataset-native-20261227"></a>

### Independent PyTorch · astra3-lmdeploy-dataset-native-20261227

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_dataset.py::test_lmdeploy`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$PN" -P -B "$D/run_lm.py" --out "$WORK/native"
```

Original task launcher: `astra3 LMDeploy dataset single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, scoped KV fraction 0.5, original pytest node, Slurm 0:0..

Run boundary: 311470.0 on qh04, one RTX 4090. Native PyTorch control with LMDeploy 0.7.1, Transformers 4.48.3 and Qwen2-7B-Instruct 39693e977abe. Steps 311137.0 and 311309.0 timed out with the default KV fraction of 0.8. The private copy used 0.5 with full tuning, the same 810-second outer limit and the dataset routing compatibility patch. See 9c5367d. The original test was unchanged. All 1,000 chat requests returned HTTP 200 and nonempty choices. Cleanup reported one leaked semaphore. This result covers only this configuration and grants no Jittor, numerical or performance credit. JUnit SHA-256 0a54305e67f3fa21f4b4c9285487ff8a714780c71fd72e4b67df39860e3751c5.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-qwen-vl-lmdeploy-native-20261228"></a>

### Independent PyTorch · astra2-qwen-vl-lmdeploy-native-20261228

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_lmdeploy_vlm.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$exec_script"
```

Original task launcher: `astra2 LMDeploy single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with scoped LMDeploy fixes and score capture. Unmodified official pytest node. Slurm 0:0..

Run boundary: 311553.0 · qh10 · 1 × RTX 4090 · Qwen/Qwen-VL-Chat bd2c1edd · LMDeploy 0.7.1 · FFN 11008 (791060f). The native run used Transformers 4.48.3 and isolated fix 8eee23e for image numbering from the model tokenizer. Both paths had 285 input tokens and generated 17 tokens. Configurations differ. Swift inputs matched across backends, but visual features differed and the first unequal generated token was number 13. The original within-backend response assertion passed. Cross-backend L2 failed. No performance or full acceptance credit. JUnit SHA-256 4d4265bf68a8074282e8d1a28d1ddd812a6a857db3ecdd91640d789e45081dba.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-qwen-vl-lmdeploy-candidate-20261228"></a>

### Jittor · astra2-qwen-vl-lmdeploy-candidate-20261228

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_lmdeploy_vlm.py::test_qwen_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_lmdeploy_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$exec_script"
```

Original task launcher: `astra2 LMDeploy single-GPU candidate wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with scoped LMDeploy fixes and score capture. Unmodified official pytest node. Slurm 0:0..

Run boundary: 311520.0 · qh10 · 1 × RTX 4090 · Qwen/Qwen-VL-Chat bd2c1edd · LMDeploy 0.7.1 · FFN 11008 (791060f). The candidate used Transformers 4.56.2 and isolated fix fe8c16b to disable random initialization during empty model construction. Pipeline and Swift inputs had 280 and 285 tokens respectively. Both generated 14 tokens. Configurations differ. Swift inputs matched across backends, but visual features differed and the first unequal generated token was number 13. The original within-backend response assertion passed. Cross-backend L2 failed. No performance or full acceptance credit. JUnit SHA-256 8fc14d1ce5c62fab6f3e1082728b41002c5deed2328fbf208e6cda2031f04cff.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-yi-vl-native-312050"></a>

### Independent PyTorch · astra2-yi-vl-native-312050

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_yi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 Yi-VL single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped Yi-VL loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312050.0 · qh04 · 1 × RTX 4090 · Yi-VL-6B ad4c640 · Transformers 4.48.3 · Swift dc3048a · Yi f73194c. The original pytest node passed both rounds with no reply assertion. Both configurations matched on 820 state entries, inputs, 11 and 128 generated tokens and replies. The two rounds had 538,544 and 5,837,118 unequal scores with maximum absolute differences of 0.21875 and 0.25. L2 failed. Full acceptance remains open. JUnit SHA-256 342d47b4b164e7576e836b25ef3c492b23d0a9f7cb190ccf6557589be27328e1.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-yi-vl-candidate-312319"></a>

### Jittor · astra2-yi-vl-candidate-312319

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_yi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run3.py"
```

Original task launcher: `astra2 Yi-VL single-GPU candidate wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped Yi-VL loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312319.0 · qh15 · 1 × RTX 4090 · Yi-VL-6B ad4c640 · Transformers 4.48.3 · Swift dc3048a · Yi f73194c. The original pytest node passed both rounds with no reply assertion. Both configurations matched on 820 state entries, inputs, 11 and 128 generated tokens and replies. The two rounds had 538,544 and 5,837,118 unequal scores with maximum absolute differences of 0.21875 and 0.25. L2 failed. Full acceptance remains open. The candidate used FP32 rotary frequencies and prebuilt BF16 FlashAttention extensions (e2a989a) with zero fallback. Steps 312051.0 and 312174.0 timed out. JUnit SHA-256 59cb9407144afabd0ea8146a34f47740e5c6cb49242813490ed2c4e79583d4d4.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-codegeex4-native-312408"></a>

### Independent PyTorch · astra2-codegeex4-native-312408

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.6.0+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_codegeex4`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 CodeGeeX4 single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped CodeGeeX4 loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312408.0 · qh04 · 1 × RTX 4090 · ZhipuAI/codegeex4-all-9b · Transformers 4.56.2. The original test passed four rounds without a reply equality assertion. Both runs used the legacy generation cache API. Of 284 state entries only the rotary frequency buffer dtype differed (native BF16, candidate FP32). Over the first eight matching inputs in round two, 853,940 scores differed with a maximum absolute difference of 0.1875. At step eight the native run chose 99343 and the candidate chose 102394. L2 failed. Full acceptance remains open. JUnit SHA-256 121fda4668e8dcf65471fcfc1e9d4bf46587a093d089ef6d9cc0f5755d257858.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-codegeex4-candidate-312409"></a>

### Jittor · astra2-codegeex4-candidate-312409

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_codegeex4`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 CodeGeeX4 single-GPU candidate wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped CodeGeeX4 loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312409.0 · qh04 · 1 × RTX 4090 · ZhipuAI/codegeex4-all-9b · Transformers 4.56.2. The original test passed four rounds without a reply equality assertion. Both runs used the legacy generation cache API. Of 284 state entries only the rotary frequency buffer dtype differed (native BF16, candidate FP32). Over the first eight matching inputs in round two, 853,940 scores differed with a maximum absolute difference of 0.1875. At step eight the native run chose 99343 and the candidate chose 102394. L2 failed. Full acceptance remains open. The candidate loaded prebuilt BF16 FlashAttention extensions with zero fallback. JUnit SHA-256 1b51c7da07093641781a958a80cb1af9595a022638dd87dc8fcd8926bee37316.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-valley-native-312834"></a>

### Independent PyTorch · astra2-valley-native-312834

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.5.1+cu124; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_valley`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 Valley single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped Valley loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312834.0 · qh08 · 1 × RTX 4090 · Valley-Eagle-7B 4817fd0 · Transformers 4.55.2 · Swift ff512877 · Valley 17e564d. The original pytest node passed both rounds with no reply assertion. Both configurations matched on 1187 state entries, inputs, 8 and 7 generated tokens and replies. The two rounds had 1,040,978 and 957,279 unequal scores with maximum absolute differences of 0.1875 and 0.25. L2 failed. Full acceptance remains open. JUnit SHA-256 6c25ca5fb78a647de04ced44050c68c6a08028e1776fde9f5325d75b2d90dea3.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-valley-candidate-312909"></a>

### Jittor · astra2-valley-candidate-312909

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | 0 → 0 |

Fallback figure is the recorded parent-process probe; worker-local placement requires the separate trace and is not inferred from this field alone.

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_valley`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run2.py"
```

Original task launcher: `astra2 Valley single-GPU candidate wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper with the scoped Valley loader and score capture. Original pytest node. Slurm 0:0..

Run boundary: 312909.0 · qh15 · 1 × RTX 4090 · Valley-Eagle-7B 4817fd0 · Transformers 4.55.2 · Swift ff512877 · Valley 17e564d. The original pytest node passed both rounds with no reply assertion. Both configurations matched on 1187 state entries, inputs, 8 and 7 generated tokens and replies. The two rounds had 1,040,978 and 957,279 unequal scores with maximum absolute differences of 0.1875 and 0.25. L2 failed. Full acceptance remains open. The candidate used FP32 rotary frequencies and BF16 vision attention parameters with zero fallback. The first candidate job 312835 timed out. JUnit SHA-256 0376930cb3206a4565a952baae2a629bbda13ae95963e799b622eb474a13e8ee.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-moe-native-312933"></a>

### Independent PyTorch · astra2-moe-native-312933

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_moe`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 MoE single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with offline model and dataset paths and training observations. Slurm 0:0..

Run boundary: 312933.0 · qh06 · 1 × RTX 4090 · Qwen1.5-MoE-A2.7B-Chat-GPTQ-Int4 · Transformers 4.55.2. Native pytest passed. The run used 100 examples each from Chinese and English Alpaca, trained for 25 steps, saved the adapter and ran inference on two examples. All 99 training microbatches and five evaluation batches had finite losses. The gradient norm was NaN at step 1 and finite at logged steps 5, 10, 15, 20 and 25. Native execution only. Cross-framework acceptance remains open. JUnit SHA-256 44dacfac3cb52e55d1e51b844d4a6cc29f0e060a414bc607441ee70a23952267.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-gpt-oss-native-313435"></a>

### Independent PyTorch · astra2-gpt-oss-native-313435

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_llm.py::test_gpt_oss`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_llm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 GPT-OSS single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with offline weights and Triton kernels. Slurm 0:0..

Run boundary: 313435.0 · qh04 · 1 × RTX 4090 · GPT-OSS-20B MXFP4 · Transformers 4.56.2. Native pytest passed with 73 input tokens. Scores were retained for 128 steps over 201088 entries per step. Cross-framework numerical validation remains open. JUnit SHA-256 2da3caeab57e2a903da1aa76e79d3e38622884c1545d9dd21c5072d33ef6baa6.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-streaming-native-ce128-313664"></a>

### Independent PyTorch · astra2-streaming-native-ce128-313664

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_sft.py::test_llm_streaming`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_sft.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py"
```

Original task launcher: `astra2 streaming CE128 single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with offline data and weights, tiled FP32 loss and a scripted stdin exchange. Slurm 0:0..

Run boundary: 313664.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · Transformers 4.56.2. Native execution passed with an adaptation. The original test arguments and 96 Chinese-C4 shards were retained. FP32 cross-entropy and its backward pass used 128-token tiles with a global reduction. Losses were finite across 64 microbatches in 16 steps. After saving and merging LoRA, a greeting supplied on stdin received a nonempty reply. Neither unmodified execution nor cross-framework acceptance is claimed. JUnit SHA-256 92f49aa4dc9a72a90e31582825a863e9638ec833f72820c996d22cf354b76a11.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-vl-rows-native-313761"></a>

### Independent PyTorch · astra2-vl-rows-native-313761

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_logprobs.py::test_vllm_vlm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu frame_worker.py
```

Original task launcher: `astra2 Qwen2-VL single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with adapted vLLM vision batching and prebuilt FlashInfer sampling. Slurm 0:0..

Run boundary: 313761.0 · qh04 · 1 × RTX 4090 · Qwen2-VL-7B-Instruct · vLLM 0.29.0. Native execution passed with an isolated vision backend. Temporal batches and 8192-row tiles for the pointwise MLP and rotary embedding preserved full-frame attention, all inputs, the 32768 context limit and 0.9 memory fraction. KV capacity reached 42288 tokens. Two samples used 1504 prompt tokens and generated 55 tokens. Neither unmodified nor cross-framework acceptance is claimed. JUnit SHA-256 65247bcd78ffc88df8a2f44c62a8f6db996aec38697e1637a5f78c7f71d92a61.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-full-aligner-native-20261228"></a>

### Independent PyTorch · astra3-full-aligner-native-20261228

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_freeze.py::test_full_aligner`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$M/run.py"
```

Original task launcher: `astra3 full aligner native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 314071.0 trained Qwen2-VL-7B-Instruct on one RTX 4090 on cscg-qh04. The original test requested devices 0,1. The guard retained the assigned device 0. The native run completed five steps with the language and vision backbones frozen and 44,575,744 trainable aligner parameters. Two-GPU topology, Jittor and numerical agreement remain unverified. SHA-256 (JUnit) 8ef3e9ee61a8eeaf3d1352974d2cd045e91687350670def71a5e3a187ffbc3bf.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-314248"></a>

### Independent PyTorch · astra2-offload-native-314248

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_5_omni`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 314248.0 · cscg-qh04 · 1 × RTX 4090 · Qwen/Qwen2.5-Omni-7B · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=9.0 · gpu_memory_utilization=0.6 · max_model_len=8192. Native run passed with built-in vLLM weight offloading and the original inputs and assertions. This records only the adapted native run. Fixed-version and cross-framework numerical acceptance remain open. JUnit SHA-256 74e2681cd2e24f0a1ad41157c9e5fca6aeae5bd135238c48f5b5f971f94b06d5.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-314545"></a>

### Independent PyTorch · astra2-offload-native-314545

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_minicpmv_2_5`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with checkpoint BPE and vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 314545.0 · cscg-qh06 · 1 × RTX 4090 · OpenBMB/MiniCPM-Llama3-V-2_5 · vLLM 0.29.0 · float16 · cpu_offload_gb=7.0 · gpu_memory_utilization=0.6 · max_model_len=4096. Native run passed with the original tokenizer.json restoring BPE merges and line breaks (19 prompt tokens before image expansion), built-in vLLM language-layer weight offloading and the original inputs and assertions. This records only the adapted native run. Fixed-version and cross-framework numerical acceptance remain open. JUnit SHA-256 6169869767d50bd22035d41cb90347219364951a6962f21ffc70936fbd675713.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-314868"></a>

### Independent PyTorch · astra2-offload-native-314868

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_glm4_1v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 314868.0 · cscg-qh04 · 1 × RTX 4090 · ZhipuAI/GLM-4.1V-9B-Thinking · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=11.0 · gpu_memory_utilization=0.6 · max_model_len=4096. Native execution used vLLM MLP weight offloading. The original node prints the response without a text assertion. A separate check confirmed a nonempty response with 741 input tokens and 64 generated tokens at the length limit. This records only adapted native execution. JUnit SHA-256 22a4618d24d347092cf97345dffb7b737d5fc6e6fbdefb687603e6904f5672c8.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-glm41-template-native-314982"></a>

### Independent PyTorch · astra3-glm41-template-native-314982

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_glm4_1v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$DIR/runner.py"
```

Original task launcher: `astra3 GLM-4.1V native single-GPU template wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 314982.0 ran GLM-4.1V-9B-Thinking with Transformers 5.13.0 on one RTX 4090 on cscg-qh04. The guard restricted the requested devices 0,1,2,3 to the allocated device 0. All 10,292,777,472 BF16 parameters were on cuda:0. Swift and Jinja produced identical nonempty text for the same two images at the original 128-token limit. The assertion compares template outputs only. Answer completeness, semantic accuracy, multi-GPU execution and Jittor remain unverified. SHA-256 (JUnit) cf521140f12818f6cf3bda4e075ccb48699d8bde37bc709846a15f26af29be29. SHA-256 (UTF-8) da783cbbfd12b306e81de2d9ce058b1f96d7d61f44d0169a6aecc5fef454cefc.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-315125"></a>

### Independent PyTorch · astra2-offload-native-315125

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_glm4v`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 315125.0 · cscg-qh04 · 1 × RTX 4090 · ZhipuAI/glm-4v-9b · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=16.0 · gpu_memory_utilization=0.6 · max_model_len=4096. Native execution used vLLM weight offloading for language MLP and attention projections. The original node prints the response without a text assertion. A separate check confirmed a nonempty response with 1612 input tokens and 64 generated tokens at the length limit. This records only adapted native execution. JUnit SHA-256 4b4b6e8dcb2637580a2ecb5f791e79b9efc0e9a015ef18927c2df1754c321669.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-315247"></a>

### Independent PyTorch · astra2-offload-native-315247

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_kimi_vl`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
$P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 315247.0 · cscg-qh10 · 1 × RTX 4090 · moonshotai/Kimi-VL-A3B-Instruct · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=23.0 · gpu_memory_utilization=0.6 · max_model_len=4096. Native execution used vLLM weight offloading for routed experts (23.38 GiB measured). The original node prints the response without a text assertion. A separate check confirmed a nonempty response with 808 input tokens and 64 generated tokens at the length limit. This records only adapted native execution. JUnit SHA-256 8993a6bedb1593f7c46622975c6bd01cde8dd4ae5b80f32920e270d245b14856.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-offload-native-315541"></a>

### Independent PyTorch · astra2-offload-native-315541

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_qwen2_audio`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
SAMPLING_RATE=16000 SWIFT_AUDIO_LOAD_BACKEND=librosa $P -BSu worker.py
```

Original task launcher: `astra2 single-node multimodal single-GPU native deployment`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with vLLM CPU weight offloading. Slurm 0:0..

Run boundary: 315541.0 · cscg-qh04 · 1 × RTX 4090 · Qwen/Qwen2-Audio-7B-Instruct · vLLM 0.29.0 · bfloat16 · cpu_offload_gb=9.0 · gpu_memory_utilization=0.6 · max_model_len=8192. Swift resampled the original weather.wav to 16 kHz with librosa. Default resampling previously failed the text assertion. Native run passed with built-in vLLM weight offloading and the original inputs and assertions. This records only the adapted native run. Fixed-version and cross-framework numerical acceptance remain open. JUnit SHA-256 60b46cf0fdc8a67ddaac908dfce68b4b29c972d040a8b933d2893bbda0d7f849.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-logprobs-vllm-native-20261229"></a>

### Independent PyTorch · astra3-logprobs-vllm-native-20261229

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_logprobs.py::test_vllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm.py" --out "$WORK/native"
```

Original task launcher: `astra1 logprobs vllm single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: 274132.0 passed the native deployment functional test on one RTX 4090 on qh04. Both regular and streaming requests returned HTTP 200. Both answers were 28622 instead of 28782. Numerical and performance checks remain open..

Run boundary: 274132.0 passed the native deployment functional test on one RTX 4090 on qh04. Both regular and streaming requests returned HTTP 200. Both answers were 28622 instead of 28782. Numerical and performance checks remain open.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-logprobs-vllm-origin-native-20261229"></a>

### Independent PyTorch · astra3-logprobs-vllm-origin-native-20261229

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_logprobs.py::test_vllm_origin`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_logprobs.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$PN" -P -B "$LOCAL_WRAPPER/run_vllm_origin.py" --out "$WORK/native"
```

Original task launcher: `astra1 logprobs vllm_origin single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: 274249.0 passed the native deployment functional test on one RTX 4090 on qh04. Both regular and streaming requests returned HTTP 200. Both answers were 28622 instead of 28782. Numerical and performance checks remain open..

Run boundary: 274249.0 passed the native deployment functional test on one RTX 4090 on qh04. Both regular and streaming requests returned HTTP 200. Both answers were 28622 instead of 28782. Numerical and performance checks remain open.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-ovis16-gemma-native-318115"></a>

### Independent PyTorch · astra3-ovis16-gemma-native-318115

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_template/test_vision.py::test_ovis1_6`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$DIR/runner.py"
```

Original task launcher: `astra3 Ovis1.6 Gemma2 native single-GPU template wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 318115.0 passed the native Ovis1.6-Gemma2-9B template test on one RTX 4090 on cscg-qh10. Transformers 4.51.3 loaded all 10,206,910,518 BF16 parameters on cuda:0. The guard restricted visibility from 0,1,2,3 to the allocated device 0. The original image and assertion were unchanged. Input IDs, generated IDs and replies matched across Swift and Jinja for both turns. This covers native single-GPU functionality only. Jittor, multi-GPU execution and performance remain unverified. SHA-256 (JUnit) 98ce81291bf6c0c7e63f83e71358c451a8de7d6cd669f5144667bac827b4ac06.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-deepseek-ocr-native-20261230"></a>

### Independent PyTorch · astra3-deepseek-ocr-native-20261230

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_deepseek_ocr`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$R/runner/run.py"
```

Original task launcher: `astra3 DeepSeek-OCR native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 318831.0 on one RTX 4090 on qh04 with DeepSeek-OCR, vLLM 0.29.0 and Transformers 5.13.0. The test prints the reply. The re-encoded response from 300951.0 differs at token 21. Native functionality only. Numerical parity and performance remain unverified. JUnit SHA-256 92e640c93de71797054a3a838ee95fe5588a7d6aae6563e79dedeef4c61f7374.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-deepseek-vl2-native-20261230"></a>

### Independent PyTorch · astra3-deepseek-vl2-native-20261230

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_vllm_vlm.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$R/runner/run.py"
```

Original task launcher: `astra3 DeepSeek-VL2 Tiny native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 318896.0 on one RTX 4090 on qh04 with DeepSeek-VL2 Tiny, vLLM 0.29.0 and Transformers 5.13.0. Warmup in 318832.0 used a candidate-only interpolation helper. With native timm interpolation, the original text assertion passed and the reply matched 304709.0. Engine shutdown logged a cleanup warning. Native functionality only. Numerical parity and performance remain unverified. JUnit SHA-256 963be3fcc230d066dcf062d3bc39dc4e1bd2e868095f0069c216349825c47cd1.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-dataset-pt-native-20261230"></a>

### Independent PyTorch · astra3-dataset-pt-native-20261230

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/deploy/test_dataset.py::test_pt`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/deploy/test_dataset.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -BuP "$root/native_run.py"
```

Original task launcher: `astra3 Transformers dataset native single-GPU wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 318977.0 on one RTX 4090 on qh04. Transformers 5.13.0 loaded Qwen2-7B-Instruct in BF16. All 1,000 responses contained choices. Empty texts numbered 514. As in earlier deployment controls, a private protocol copy accepts the dataset routing field and omits it from the wire payload. Native functionality only. JUnit SHA-256 8a2f036648906237585781969f48ad2e33a481c198a5725676b74381a586a143.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-qwen2-managed-candidate-319117"></a>

### Jittor · astra2-qwen2-managed-candidate-319117

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; Jittor/compat 2.0.2 / 2.0.2, torch API 2.0.2; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/general/test_model.py::test_qwen2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/run.py" cuda
```

Original task launcher: `astra2 Qwen2 managed CUDA candidate`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node under an isolated managed allocator. Slurm 0:0..

Run boundary: 319117.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · Jittor managed allocator with zero fallbacks at the end of parameter verification. The original test passed under this configuration. Both ModelScope and Hugging Face tokenizer paths resolved offline. The loader retained cuda:0, FP32 and the FlashAttention 2 setting. All 339 parameters used managed CUDA memory and matched the per-tensor SHA-256 digests of the source weights converted to FP32, totaling 30,462,466,048 bytes. Loading only. No forward pass or attention kernel ran. JUnit SHA-256 ecda01d74fdd4eba9baf0ce0ad4ef6f24b4d9a4f925db4ce3532cb82d6848d6c.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-qwen2-managed-native-319146"></a>

### Independent PyTorch · astra2-qwen2-managed-native-319146

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/general/test_model.py::test_qwen2`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/general/test_model.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$BASE/pool-run.py" cuda
```

Original task launcher: `astra2 Qwen2 managed CUDA native`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node under an isolated managed allocator. Slurm 0:0..

Run boundary: 319146.0 · qh04 · 1 × RTX 4090 · Qwen2-7B-Instruct · PyTorch with a scoped managed memory pool. The original test passed under this configuration. Both ModelScope and Hugging Face tokenizer paths resolved offline. The loader retained cuda:0, FP32 and the FlashAttention 2 setting. All 339 parameters used managed CUDA memory and matched the per-tensor SHA-256 digests of the source weights converted to FP32, totaling 30,462,466,048 bytes. Loading only. No forward pass or attention kernel ran. JUnit SHA-256 efebd9df8650f91e8dce1640baf4403089d5805d1600b437683d49780966e95c.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra3-padding-mllm-native-282726"></a>

### Independent PyTorch · astra3-padding-mllm-native-282726

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.13.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/test_align/test_padding_side.py::test_mllm`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_padding_side.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
timeout -k 10s 14m "$P" -B -u "$LOCAL_WRAPPER/full58/run.py"
```

Original task launcher: `single-GPU padding-side native pytest wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Native pytest passed on one RTX 4090 on qh04 in 282726.0. Each padding side trained for 124 steps, followed by two inference runs of 20 examples each. The Jittor test crashed during inference. Resumed stages are reported separately..

Run boundary: Native pytest passed on one RTX 4090 on qh04 in 282726.0. Each padding side trained for 124 steps, followed by two inference runs of 20 examples each. The Jittor test crashed during inference. Resumed stages are reported separately.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-astra2-hf-dpo-native-321082"></a>

### Independent PyTorch · astra2-hf-dpo-native-321082

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/megatron/test_rlhf.py::test_hf`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/megatron/test_rlhf.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -Bu "$DIR/run.py"
```

Original task launcher: `astra2 HF DPO single-GPU native wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Original pytest node with offline asset paths and training observations. Slurm 0:0..

Run boundary: 321082.0 · qh09 · 1 × RTX 4090 · Qwen2.5-3B-Instruct · Transformers 4.56.2. Native pytest passed with the offline model and original dataset. The launcher restored the single Slurm device after collection. DPO completed 100 updates and saved a LoRA adapter. Inputs, labels and positions matched the preprocessing digests for all 1,598 training microbatches. All training losses were finite. PyTorch warned once that no checkpoint input required gradients. All 21 logged gradient norms were finite and positive. Cross-framework acceptance remains open. JUnit SHA-256 683848656a4ebfbed66dc2504125754858886656528566242c4b4649440df742.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-compat6-freeze-lora-vit-native-20270101"></a>

### Independent PyTorch · compat6-freeze-lora-vit-native-20270101

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 1 × NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_freeze.py::test_lora_vit`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$M/run.py"
```

Original task launcher: `compat6 native ViT training wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 324801.0 on qh04 completed five steps with Qwen2-VL-7B-Instruct (ddf2be4) and Transformers 5.13.0 on 38 training and two validation examples. The allocation guard kept device 0 visible when the test requested 0,1. Only the vision backbone used LoRA. Peak sampled memory was 18752 MiB. Native control only. Jittor acceptance remains open. SHA-256 (adapter) ef873146911d009ef23fae4fd52b91a450dcd00adeab15938c59ed20328c3e1c.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-compat6-freeze-full-vit-native-20270101"></a>

### Independent PyTorch · compat6-freeze-full-vit-native-20270101

| Device | Selected | Pass | Fail | Skip | Collection errors | Exit | Fallback |
|---|---:|---:|---:|---:|---:|---:|---|
| CUDA · 2 × NVIDIA GeForce RTX 4090 | 1 | 1 | 0 | 0 | 0 | 0 | Not instrumented |

Software: Swift 4.5.2; native PyTorch 2.11.0+cu130; [Swift source](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2).

Complete collected official node IDs:

- [`tests/train/test_freeze.py::test_full_vit`](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/train/test_freeze.py)

Original CLI (path roots substituted; stdout redirection omitted):

```bash
"$P" -B -u "$M/run.py"
```

Original task launcher: `compat6 native ViT training wrapper`. Task-local launcher is not included in this public repository.

Command provenance: Private wrapper, original pytest node, Slurm 0:0..

Run boundary: 324945.0 on qh04 completed five steps with Qwen2-VL-7B-Instruct (ddf2be4) and Transformers 5.13.0 on 38 training and two validation examples. One process used automatic placement across two GPUs. Only the 631,183,360 vision backbone parameters were trainable. Per-device sampled memory peaked at 12444 and 11312 MiB. The run recorded hashes of four model shards and the optimizer and scheduler files. Backward emitted an AccumulateGrad stream mismatch warning. Native control only. Jittor acceptance remains open. SHA-256 (trainer_state.json) f3b38c9699660b81e18ecaebf38895c9ea6f9aa5feefee33765218c409444985.

Level boundary: original official pytest outcome only. Numerical parity and performance are separately recorded below; the full unit-test row is not accepted.

<a id="execution-performance-companions"></a>

### Companion performance measurements (not official pytest)

The task-local benchmark scripts named below were run under separate candidate and native interpreters; they are not the repository official-test runner and are not published as a reproducible tool here.

| Source test file | Task-local tool | Measured case | Candidate/native latency ratio | Peak allocation ratio | Result / boundary |
|---|---|---|---:|---:|---|
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | mask_before_exp_large_finite_padding | 1.009 | 0.520 | Passed; two selected CUDA helper cases; peak equals live baseline in both cases |
| `tests/utils/test_teacher_advantage.py` | `bench_teacher_advantage_l4.py` | ignore_nonfinite_padding | 0.890 | 0.618 | Passed; two selected CUDA helper cases; peak equals live baseline in both cases |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | scalar_coef | 1.133 | 0.625 | Passed; three selected CUDA helper cases |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | no_teacher | 2.353 | 1.000 | Passed; three selected CUDA helper cases |
| `tests/utils/test_multi_teacher.py` | `bench_multi_teacher_l4.py` | zero_coef | 2.345 | 1.000 | Passed; three selected CUDA helper cases |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | full | 2.873 | 0.455 | Passed; four forward branches only; backward performance remains open |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | mixed | 2.944 | 0.455 | Passed; four forward branches only; backward performance remains open |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | zero_lambda | 2.935 | 0.455 | Passed; four forward branches only; backward performance remains open |
| `tests/train/test_rlsd_reweight.py` | `bench_rlsd_l4_v2.py` | negative_only | 2.180 | 0.455 | Passed; four forward branches only; backward performance remains open |
| `tests/megatron/test_ray_gkd.py` | `bench_ray_extract_active_l4_v2.py` | bounded extract-active companion | 2.034 | 0.835 | Passed; bounded teacher extraction case only; full task remains open |

These measurements are companions to selected original nodes, not additional official pytest passes or a whole-row L4 claim.

