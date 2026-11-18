# Swift dataset inference on CUDA — bounded result / CUDA 限定验证

- Slurm: `188171.148`, `COMPLETED 0:0`, 1 GPU, 8 CPUs, 32 GiB, 41 s; `pytest` 1 passed, 0 failed, 0 skipped; fallback delta 0.
- Public source: `tests/infer/test_main.py::test_dataset(infer_backend='transformers')` at Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. The adapted collectable node is `tests/test_public_swift_infer_local_dataset_cuda.py::test_public_swift_infer_stream_two_local_dataset_rows_cuda`.
- Configuration: two local rows, Qwen2.5-1.5B-Instruct, `swift infer --val_dataset --stream true`, TransformersEngine/Jittor CUDA, 338 parameters on `cuda:0`. The normalized Arrow user message has exactly `role`, `content`, `loss: null`, `loss_scale: null`.
- Runtime identity: Jittor `fa124604ffbca11ec2236b647d0725621d5b1298`; compat `f82913e38fbf0487e64a898449a75e1021e520c4`; jittor-torch `344749b472e7a2465578e0c96fcdbce68da6f3e1`; loaded core SHA256 `4ab2e00a741a97e87db273ebac87370da1fb3ba45deee37b8946dd6a02a2ffbf`. Full hot cache: 1,428 nonlock files unchanged, one pinned mutable lock.
- Portable exact scripts and non-sensitive two-row fixture: [package README](../../tools/cuda_validation/swift_infer_dataset_v6/README.md). The package keeps source/cache manifests and the strict runner; it requires external model, environment and cache inputs. Its host-only gate passed 7 positives and 11 negatives.
- Original terminal receipt SHA256: `e92b5c81ad393b46b477e950325d025d5cdc6a900df54b33033bd68e16c22b9a`; original request SHA256: `b6663015ccdb8ec20ab1995e5cdab855573d787978d5e370de38381f7de00a74`. All 16 original raw files were independently matched to the following hashes. `SHA256SUMS` SHA256: `08c64b8a9d383ba9a45888af028f64ed593961bfbd6f92ce8ab35488eae11a5c`.
- Previous `188171.146 FAILED1` is retained; its receipt SHA256 is `dcc0a5336d1a9c112d0ba86ee629093c52ef15755be58df8d11ae1b7158175be`.

| Original artifact | SHA256 |
|---|---|
| `SHA256SUMS` | `08c64b8a9d383ba9a45888af028f64ed593961bfbd6f92ce8ab35488eae11a5c` |
| `cli-command.json` | `c7d29bda885ad569e1f3d954ceb3ce7da415b6bf519caae550baa2619ef9de74` |
| `cli-exit-code.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `cli-runtime.json` | `a05af15f8978641b5b459a45bd208478aa6728f624d0389295a046f79ba121a6` |
| `cli-stdout.log` | `99e2b26bbc821b438e67e000e34aa827adbc163255f89324b57bbbfd539b8bd4` |
| `exit-code.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `identity-after.json` | `de2e55972f46050df3eaa8f135e0023ac56f684d7e955a47390e686a051aef79` |
| `identity-before.json` | `8d542fc95df6d367c1c62f876e6499d1f04290cdfc106f7e0e78c44898404fe3` |
| `infer-result.jsonl` | `1fb79983cf8a930d6a95df7ed37987c668ac34feb973112d4a4ee339cfd21f3d` |
| `junit-gate.json` | `128318282e203a578392fd6a7316a261dec2590724d9df855e5a90dc39f6a494` |
| `junit.xml` | `c36fa8036bb116fff08b9743f645e410a39d3ee0f8583d7414d23045d82a0682` |
| `pytest-exit-code.txt` | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| `pytest.log` | `7da8d97f3e74d2cf0cab43cf1548e35ee7146a774b411cab6f87db4ffa3261b0` |
| `sitecustomize-process-trace.jsonl` | `7cbd92b4454bd6db2a05c4d7a29645c3d5660883814db23173cea6025329d9cb` |
| `step.txt` | `511a551079c871ff400075797d68d45e87fc5bae9361c70bb5cbcfa082b672dd` |
| `strict-result.json` | `7ff7ec52718f0fdd6a3d3ae4c306a2e69fe4f88dd133591dbbea69af66dca5a7` |

This is an adapted bounded result. It does not complete the original remote Qwen2-7B/Alpaca node or the full upstream test, and does not cover model answer quality, throughput, other inference engines, distributed inference, or HTTP clients. The formal 151 count is unchanged.

本项仅登记本地两行、单卡适配配置；原远端模型与数据集、完整原测试及其他后端仍未验收。
