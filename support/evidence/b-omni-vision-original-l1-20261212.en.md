# Omni original-case CUDA L1

The fixed node `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni` (ff512877) passed its unchanged assertions at candidate Step 258356.4: one RTX 4090, 1 passed / 0 skipped, zero fallbacks. Complete Native reference 256447.0 is reused.

Requests retain Qwen2.5-Omni-7B revision 966424e7, the original image, 128 tokens, temperature=0 and seed=42. Both default and jinja greeting/image sequences completed. The four input-ID lengths are 20/771/20/771 and generated-ID lengths are 9/25/9/25. All four complete input and generated token sequences match Native exactly, as do the generated texts.

Audio=True, talker and FP32 token2wav remain enabled. All five shards loaded, and all 2447 original parameters physically reside on cuda:0. The counts and element totals for 1346 BF16 thinker, 293 BF16 talker and 808 FP32 token2wav parameters match Native. This establishes residency and dtype, not an elementwise comparison of all loaded parameter values. Original functions, helpers, configuration and assertions remain unchanged, without forward hooks or runtime mathematical overrides.

Repairs cover mathematical delegates, the complete cat path, scalar-bound arange and stack placement. The newest nineteen controls had five failures before repair; Native 258356.2 and repaired candidate 258356.3 each passed nineteen cases with zero skips, and candidate zero fallbacks. Earlier failures 256664.1, 256684.4, 257912.4 and 258313.4 remain retained. See [prior components and boundaries](b-omni-placement-components-20261212.en.md).

Only this node's candidate CUDA L1 is added. Tree 1130e545/C617 is an incompletely published integration snapshot, not a certified default installation. Independent numerical-logit L2, default-installation and complete-node acceptance remain open. Matching text/tokens does not replace the .01/.01 numerical comparison. L2/L3/L4 and complete-node counts do not increase.

All 74 archive files / 1,285,728 bytes were verified individually with SHA-256; raw logs remain outside the repository. The sampled process-memory lower bound is 22,658 MiB including context, useful for scheduling only, not an exact transient peak or L4. See [structured evidence](b-omni-vision-original-l1-20261212.json).
