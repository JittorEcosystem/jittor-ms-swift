# Isolated CUDA checks for unit group 2

These files run in separate validation processes. The distribution registers no hooks. Keep the independent native reference, official model, assertions and thresholds.

- For InternVL2.5-4B with LMDeploy 0.7.1, verify the SHA-256 of `lmdeploy/turbomind/deploy/module.py` is `a290331864bad6b7257be849e95eae5b32e739a2177f62f40d531e6d076f0490`. Apply `lmdeploy-071-qkv.patch` to the isolated candidate copy. Check the bias shape [2560] and matrix shape [2, 2560]. See [307325.0](../../support/evidence/lmdeploy-internvl2_5-pipeline-307325.en.md).
- For the two Guard models with Transformers 4.56.2, call `rope_sleef.install()` before model construction in an isolated candidate process. This only covers Qwen3 default RoPE with head width 128 and base 1,000,000. Compile SLEEF 3.8 using the command below and place standalone.so next to the script. See [307370.0](../../support/evidence/qwen3guard-complete-l2-307370.en.md) and [307423.0](../../support/evidence/yufeng-complete-l2-307423.en.md).
- For Llama3 with Transformers 4.48.3, call `rope5.install()` in the isolated candidate process. It retains the original interpolation formula and evaluates the two terms separately before addition to preserve FP32 rounding.
- `target_build.py` resumes offline builds only for isolated Linux-6.1.188-xcc and arch4dd62c4bba caches with existing build records. Retain the original interpreter, compiler, CUDA architecture, JITTOR_HOME, JITTOR_TORCH_EXTENSIONS_DIR and JITTOR_FLASH_ATTN_JITTOR_SRC. Set CUDA_VISIBLE_DEVICES to an empty string. The script locates ABI-matched cores through the recorded flash_api command and uses the Jittor builder for verification and compilation. Never reuse incompatible targets.

Run from the SLEEF 3.8 source root. The archive SHA-256 is `a12ccd50f57083c530e1c76f10d52865defbd19fc9e2c85b483493065709874a`.

```bash
gcc -O2 -fPIC -shared -ffp-contract=off -DENABLE_PUREC_SCALAR -Isrc/common -Isrc/arch -Isrc/libm src/libm/sleefsimdsp.c src/libm/rempitab.c -lm -o standalone.so
```

### MiniCPM4-0.5B diagnostics

In an isolated host process, call `minicpm4_cache.build` with the model configuration, the SLEEF library path above and the path to MKL 2024.2.0 libmkl_rt.so.2. This covers 32,768 short-context positions. All 290 state entries matched in 309702.0. Per-request prefix checks with `pairing.Pairing` showed divergence at position 41 of the second turn. Across comparable positions, 7,089,274 scores remained outside tolerance. CUDA L2 failed.

### Text rotary frequencies in vision models

Use the same standalone.so in an isolated candidate process. With Transformers 4.51.3 call `minicpm_vision_rope.install('minicpmv')` for MiniCPM-V 4.5 or `minicpm_vision_rope.install('minicpmo')` for MiniCPM-o 2.6. For Ministral 2512 call `yarn_sleef.install()` with the existing separate YaRN products and Transformers 5.7.0. These paths require base 1,000,000 and width 128. Acceptance also requires the entire loaded state and BF16 sine and cosine checks for the recorded positions.

### Isolated XComposer2.5 configuration

The original test_xcomposer2_5 passes torch.float16 as its second positional argument. xcomposer25.patch accepts torch_dtype by position or keyword and returns the model after both device hooks are installed. Apply with git apply -p4 only to an isolated ff512877 copy. Run python3 tools/unit_cuda_mac2/check_xcomposer25.py to verify binding and hook sites in a temporary copy. This check grants no CUDA or default installation credit.

### Qwen-VL-Chat dimensions in TurboMind

Run qwen_vl_dimensions.py with native Torch from the directory containing Qwen-VL-Chat. It checks the checkpoint metadata for w1, w2 and c_proj in all 32 layers. After confirming a width of 11008 for all 96 projections, run qwen_vl_width.py with the parent directory of each isolated LMDeploy 0.7.1 package as its argument. The original converter assigned the combined width of 22016 to each gated branch, reserving 8657043456 extra bytes. The change is restricted to the identified visual QWenLMHeadModel configuration and preserves the parameters, precision and test. Metadata validation alone grants no CUDA credit.

Run qwen_vl_meta.py from the isolated candidate directory. It scopes Transformers no_init_weights to empty Qwen vision model construction in LMDeploy 0.7.1 so random initialization cannot write to meta storage. Loading the actual checkpoint remains mandatory. Verify all 853 names and shapes before deployment. The offline probe found 579 meta parameters and 274 host parameters, all backed by checkpoint entries.

qwen_vl_format.py follows the tokenizer's from_list_format numbering and spacing for leading bare image lines. It preserves existing labels and inline markers. Supply the parent directory of the isolated lmdeploy package. The input streams in 311489.0 differed by a five-token prefix at zero-based position 14. Native step 311553.0 passed the unchanged assertion on one GPU on qh10. Candidate comparison remains separate.

### Single-GPU Yi-VL-6B configuration

`yi_vl/` contains the frequency initializer and extension loader used for 312319.0. The configuration uses Swift loader dc3048a, Yi f73194c and Transformers 4.48.3. Both runs kept the original test_yi_vl. Native 312050.0 and candidate 312319.0 matched on state, all 139 generated tokens and replies. Scores differed. This does not establish default CUDA support.

Scripts expect the worker layout. The initializer uses a separately built SLEEF FP32 xpowf. Only the command-line self-check reads a reference digest. Build both sm_89 BF16 templates (96 and 128) offline with the settings in faenv.sh and record the SHA-256 of the main and packed libraries. direct.sh selects the prebuilt module. The loader verifies a single loaded Jittor runtime, generated headers and both library digests. Binaries, models and private execution directories are excluded. compare.py accepts the two completed step directories and checks state, inputs, replies, tokens and scores. The recorded pair fails score comparison.

### CodeGeeX4 divergence review

Run `codegeex4/compare_prefix.py` with the native and candidate step directories containing JUnit, exit, receipt.json, state.json and all four logits arrays. Score diagnostics stop after the last matching input and history, including the step predicting the first divergent token. The final check still requires full state, input, token, reply and score equality. The replay of 312408.0 and 312409.0 fails as expected at the eighth token in round two.

The isolated loader in `offline.py` and `glm_dtype_fixture.py` requires the local snapshot, prebuilt extensions and private worker layout. Use it in a dedicated test process. The later offline reproducer `buffer_check.py` reads the first shard and both state receipts. Registering the loaded frequency buffer in BF16 matched its dtype and left the 256-position cache unchanged. Neither CUDA job used this later change.

### Valley loader and score check

In an isolated candidate process, add `valley/` to the module path, set `SIDE=candidate` and call `repair.install()` before model creation. This run used Transformers 4.55.2, Valley-Eagle-7B 4817fd0 and BF16. Rotary frequencies are derived from the configuration using xpowf from a private sibling file `mac2-guard26/standalone.so` verified by SHA-256. The vision attention head follows the requested precision. Leave the native process unchanged.

`python valley/compare_prefix.py <native-step> <candidate-step>` reads JUnit, exit status, model state, receipt.json and both logits arrays from each step. Only matching prefixes enter score comparisons. Full equality requires matching inputs, score hashes, generated tokens, replies and model state across both rounds.
