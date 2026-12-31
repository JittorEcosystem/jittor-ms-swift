# CUDA L1 · 304709.0

tests/test_align/test_vllm_vlm.py::test_deepseek_vl_v2

Original assertion passed on one RTX 4090 with Jittor parameters on CUDA and zero fallbacks. L1 only.

Source ff5128777dd3dc5538f1a95fbcc29442c327d7d2

- junit.xml SHA256 37ee955fed947e49025b7334d52a9f2e558a8e7c514a918233a64084f6c34214
- receipt.json SHA256 b5905b8294b9145f1edb94cb4684015faa502576263c07cd7026e9ffa969fea7
- worker-evidence.json SHA256 bf1efc260a398155893c8de6588ebb46aa765316182764d7998440ee36d3c87c

## Native comparison · 2026-12-30

318896.0 on one RTX 4090 on qh04 with DeepSeek-VL2 Tiny, vLLM 0.29.0 and Transformers 5.13.0. Warmup in 318832.0 used a candidate-only interpolation helper. With native timm interpolation, the original text assertion passed and the reply matched 304709.0. Engine shutdown logged a cleanup warning. Native functionality only. Numerical parity and performance remain unverified.

Both runs used the same model revision and image. Native generation reached the 64-token limit. Matching replies do not establish equal token scores.

- Model revision `66c54660eae7e90c9ba259bfdf92d07d6e3ce8aa`
- Image SHA256 `c3584308759f01990ce4e35dfdfd980a9eadfe38d25d1ac5ea9d01ee275069da`
- Native JUnit SHA256 `963be3fcc230d066dcf062d3bc39dc4e1bd2e868095f0069c216349825c47cd1`
- Native receipt SHA256 `0943be76b37790e005afcd438bfa88eace4774c070c86d60b1e4899466d37ca1`
- Native worker evidence SHA256 `9e06b6670819feed5c89189bf8433563b93ae0e44a5a5e98cb5de1290128e0c3`
- Native generation trace SHA256 `bd77df0de5880246f30c30f0eb942bd544cb8fc0b2aa9701cfc8460df9850b36`

## CUDA v2 scoped profile

Both passed the original English caption assertion. The candidate used a storage-preserving alias for serialization after the recorded 304622.0 failure. [Paired receipts](deepseek-vllm-pairs-318896.json) verify the single GPU per run, model revision, shared image and zero candidate fallback. Count the original test once with existing L1 credit. No model L2, training or performance credit.
