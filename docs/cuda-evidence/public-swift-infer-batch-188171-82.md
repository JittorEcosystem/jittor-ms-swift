# Public Swift /infer/ batch CUDA · 188171.82

**Validation passed / 验证通过** for this bounded adapted configuration. Formal count remains **41/151**; bounded result 40.

| Evidence | Verified result |
| --- | --- |
| Slurm | `188171.82`, cscg-qh13, actual 1 GPU, `COMPLETED 0:0` |
| Strict pytest | `fsdp-v8-9b/tools/test_public_swift_infer_batch_cuda_v8_9b.py::test_public_swift_deploy_infer_batch_endpoint_cuda`; JUnit 1 passed, 0 failed, 0 errors, 0 skipped; pytest and runner exit 0 |
| Route | Direct official `swift/cli/deploy.py` → public `deploy_main` → `SwiftDeploy` → `TransformersEngine`; local Qwen2.5-1.5B FP32 on Jittor CUDA |
| API | `POST /infer/` returned two nonempty completions with distinct IDs, 8 completion tokens each; `stream=true` returned expected HTTP 400 JSON and handler witness |
| Serving process | HTTP-serving PID `2595644` used 6410 MiB GPU memory; CUDA loaded, backend fallback count 0 |
| Module | Finder hit, loader start/completion and patched `swift.pipelines.infer.deploy` path/SHA all tied to serving PID; patched SHA-256 `8bf67fc86547205bd53c34a838e5f7e25f0132734c917bcbd1875d1b78d0acdf` |
| Cache | 10,816 complete-root entries before/after; core SHA-256 `c26c91f309fc710f8b0967ad9915ebf21892f924e1c19914aed9493d2cf1b03b`; only guarded native lock changed |
| Raw receipt | SHA-256 `5c60c8ef7eded2f81ad40aab8f702ba6998238aeaba6dcf31309041133c07a39`; 22 raw files independently rehashed |
| Raw JUnit / API / runtime | SHA-256 `5dd707569e3ed2cd5b9ab881fc212bea5c903067fac5e9ce5b5ed7d72df7382d` / `272d78cecc02196d3f312506479fdcf8c95219016eacb9dd180490c5a26167e1` / `043d09bb55401d3023ec76752531aae22f0a8eb73ed5df78bf3d6d1cbd5048ae` |
| Frozen request | SHA-256 `a5a2dfd4e8839ae005a1fd7c0c7a28b57e729cca1689deef610d951f98d32d22` |

Raw files remain under `tasks/T04-Public-Swift-Infer-Batch-Qwen-20261109/fsdp-v8-9b/runs/188171-82` in server state. Prior `188171.77` failure and the held v8.9 request remain recorded.

**Limit:** This adapted direct-script node does not cover the outer `swift` executable dispatcher, other models or engines, streaming generation, server concurrency, semantic answer quality, or training. No Jittor repository source changed in this run; there is no corresponding personal `jittor:cuda` code commit.
