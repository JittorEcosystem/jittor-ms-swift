# InternVL3-8B on one GPU with the repaired configuration

[Upstream test](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests/test_align/test_template/test_vision.py#L205) `test_internvl3_8b` · [Receipts and hashes](b-astra2-internvl3-8b-profile-20261218.json) · [Mask implementation](https://github.com/King-Wood-Shen/jittor/commit/849ddeddccfd4391557eac7bab9f0e10abb6331f)

Native PyTorch 249391.0 and Jittor 277208.0 each passed one test with zero skips on one RTX 4090 using Transformers 4.46.3 and BF16. Jittor placed all 685 parameter tensors on CUDA and recorded zero backend fallbacks. The frameworks reported peak allocations of 16,607,407,616 and 16,103,408,640 bytes respectively.

The native run used the existing pytest import overlay. A pytest plugin supplied the imports and logger from the script entry point for Jittor. The candidate kept the upstream test file, default and Jinja templates, seed 42, temperature 0, 128-token limit and original assertion. An offline proxy served the original cat.png twice. The four input lengths were 46, 1349, 46 and 1349. Output lengths were 9, 33, 9 and 33. All input and generated IDs matched exactly across frameworks. Each sequence digest covers a compact UTF-8 JSON array of integers.

The old candidate 251371.1 satisfied template equality but emitted 127 spaces after each first token. In 277058.0, changing only the keys visible to a single decoding query restored the native prefix [108386, 6313, 104139] from [108386, 220, 220]. In 277138.0, startup deployment overwrote the staged file and the digest check stopped execution. Step 277208.0 replaced the FlashAttention compatibility resource in the deployment source of tree d6523308 and verified the loaded digest.

This configuration has separate functional and generation evidence. Baseline counts remain unchanged. Full-vocabulary logits and performance were not evaluated.

## CUDA v2 review

Native 249391.0 on qh04 and candidate 277208.0 on qh11 used one RTX 4090 each. Both templates returned the same 48 characters on the image follow-up across both backends. The offline frequency difference remains recorded. [Log and JUnit digests](vision-template-pairs-1231.json) support one acceptance for the scoped test. Prior failures remain recorded. No model L2, training or performance credit.
