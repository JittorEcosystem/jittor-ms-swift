# CUDA discriminative reranker HTTP deployment

Slurm job 161055 completed with exit 0:0 in 49 seconds. The dedicated node `test_reranker_deploy_local.py::test_checkpoint_reranker_http_matches_direct_cuda` reported 1 passed in 41.95 seconds. The unchanged official client `examples/deploy/reranker/client.py` from Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` sent its original capital-of-China question and Beijing answer to a loopback Transformers service.

The HTTP response was 200 and its request hash matched the original pair. HTTP and direct CUDA inference returned the same activated score `0.3627201318740845`, with maximum absolute difference zero. The direct head shape was 1×896. The model parameters in both processes were on cuda:0 on an RTX 4090, and fallback counters stayed at zero.

The model is the existing FP32 discriminative Qwen2-0.5B checkpoint-3 from 20261019-reranker-api-three-step-cb1002dc6, with weight SHA256 `8a47a86b83d9a7c5ae122d9d831333b2a2e966e7fbc2b245d6f1cf61d6a8c2f9`. The historical probe and checkpoint metadata were verified. Both paths explicitly used its historical Qwen template, eager attention, one output and sigmoid activation. Initial job 161054 failed before serving because the local checkpoint name did not uniquely identify a Swift template. The failure and its original sources are retained.

Runtime source is Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, core and compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`, integration `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`, separate runner helper checkout `88d727951203256baa564c643c651b6f8d90fd7e`. Loaded CUDA core SHA256 `786f4480c4e4038607f0a3543f95c39a80325acbe4bccacf6473cd249ca9cc08`.


Raw logs, JUnit, source and installed identities, and both process receipts are archived in the task archive with a checked SHA256SUMS. The accepted scope is one text pair on this existing discriminative Transformers model. The BGE checkpoint, vLLM, the generative client, ranking quality and listwise training are separate.

Archived SHA256 values

- `bb8b02596c50c932d520c8a0b9a2b4527240fb88911bed5ede113ba92c8773d5` slurm-161055.err
- `e0ed58e558d3f94d04f8d68b6e862d4ccf64deda8337c41a43380a6582486523` slurm-161055.out
- `c080aeb5bfb514bf883729c08ed8ef32bf937ba8d0c030ea129c1ce6676aaf41` run-161055/junit.xml
- `1dbe38200d063b875a583c50b8f6e58d99115caa12ca4b6a7f50f969e8c1b779` run-161055/parity-receipt.json
- `cf96fc4d433d25bcd6180af823c3fa8220b19b9cb8c00638f81bbe7e7d1c6642` run-161055/server-receipt.json
