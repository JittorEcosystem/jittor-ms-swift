# CUDA sequence classification HTTP deployment acceptance

Slurm job 161051 completed with exit 0:0 in 1 minute 52 seconds. The dedicated node `test_seq_cls_deploy_local.py::test_checkpoint_seq_cls_http_matches_direct_cuda` reported 1 passed in 105.85 seconds. The pinned Swift official client from `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` ran against a loopback Transformers service using the existing two-class Qwen2-0.5B checkpoint-8 and the eight fixed query/response records from job 158981. The original records were supplied as user/assistant messages in both paths.

All eight chat completion requests returned HTTP 200 with request hashes matching the ordered original inputs. The public direct and HTTP paths agreed on all eight labels, which were all 1. The classifier head shape was 2×896. Both processes placed their parameters on cuda:0 and recorded zero fallback before and after inference. This acceptance covers the observed label-1 responses and transport parity. It provides no observed class-0 service response or accuracy claim.

Runtime identity: Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, Jittor core and compat `507742d6c03fcad9a8609d078811dc5c4f7eea00`, integration `fc5bc2c2d4a07267b0a91e5c3272dbca7388e2fe`. Separate runner helper checkout `88d727951203256baa564c643c651b6f8d90fd7e`. Loaded CUDA core SHA256 `786f4480c4e4038607f0a3543f95c39a80325acbe4bccacf6473cd249ca9cc08`. Preflight verified checkpoint weights, config, tokenizer, saved args and the sample file.


The original logs, JUnit, source hashes, service and direct receipts, and installed identity are archived under `attempt-161051/` with a checked SHA256SUMS. Training and other backends are outside the tested configuration.

Archived SHA256 values

- `7c86b69f12bc06ee8ed27ffd593100871786341fa751b3164bc381ec0b6c9cd3` slurm-161051.err
- `44b9180c56337602d1a4f13e7063b1ef2b69e05b1366937aef5057be05c07869` slurm-161051.out
- `0702560ad6d694165645cd16012979a9aa02ada6a84cfa3e2908d26de0ccde5b` run-161051/junit.xml
- `8e280afccea8615dccb660b86981202e018b4286112e394c8456b309c48fc502` run-161051/parity-receipt.json
- `0631cac636ab8c1628f2c33e7b13cca3a8b6a2aac09c38495c117b612b898439` run-161051/server-receipt.json
