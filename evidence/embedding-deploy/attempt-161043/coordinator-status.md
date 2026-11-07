# CUDA embedding HTTP deployment acceptance

Slurm job 161043 completed with exit 0:0 in 36 seconds. Pytest ran `test_embedding_deploy_local.py::test_checkpoint_embedding_http_matches_direct_cuda` and reported 1 passed in 28.31 seconds. The official Swift embedding client from `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` ran unchanged against a loopback Transformers service. The service and direct baseline loaded the same Qwen2-0.5B full checkpoint-3 and used the same four original text inputs as direct inference job 159030.

All four HTTP responses returned 200. The server prompt hashes matched the four original input texts. Both paths produced finite 4×896 matrices with maximum absolute element difference `5.066394805908203e-07` under the frozen abs/rel tolerance of `1e-5`. The separate service and direct processes placed model parameters on cuda:0 on an RTX 4090 and recorded fallback counters of zero before and after inference.

The runtime loaded Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, core and compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`, and integration `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`. The separate reference checkout used for runner helpers was `88d727951203256baa564c643c651b6f8d90fd7e`. Loaded CUDA core binary SHA256 is `786f4480c4e4038607f0a3543f95c39a80325acbe4bccacf6473cd249ca9cc08`. Preflight matched the original checkpoint, config, tokenizer, saved args, and input hashes.


Original logs, JUnit, installed metadata, separate service and direct receipts, and both matrices are in the task archive. SHA256SUMS was checked. This result covers text via the official OpenAI chat completions path on the existing local checkpoint and Transformers. The alternate embeddings route, images, other models and backends, training, and semantic quality are outside this run's scope.

Archived SHA256 values for Slurm logs, JUnit, and process receipts

- `0625618a3f95090df781d725d14f1c1e9479ef55c0e83efec93ab6da68e92b5d` slurm-161043.err
- `dd391ad227b57d0953a725d8fa854be58d22dfa91b118ef85473e85a6ffb379b` slurm-161043.out
- `6d8923474d9c7fef360d9483bebfd65b2807cf9abd1b6d7eb04873737c864ea7` run-161043/junit.xml
- `c2dfb0a9cc8562d48e5e3721b047e2bf37a35b144b9efc5d72ca4637bd615c60` run-161043/parity-receipt.json
- `4f466387c2484c122c8045489329ab83f8fd5797135a458a7d4409b705cf3725` run-161043/server-receipt.json
