# Omni construction-dtype and placement components

The fixed official node is `tests/test_align/test_template/test_vision.py::test_qwen2_5_omni`, upstream ff512877, Qwen2.5-Omni-7B revision 966424e7. Complete native reference 256447.0 is reused. The original image, 128-token request, dtypes, audio=True, talker, FP32 token2wav, and official assertions remain unchanged.

| Component | Candidate before | Native reference | Candidate after | Accepted scope |
| --- | --- | --- | --- | --- |
| Conv1d/Conv3d construction dtype | 256684.1: 11 failures among 15 | 256684.2: 15 passed | 256684.3: 15 passed | Parameter-construction component; source [PR 5](https://github.com/King-Wood-Shen/jittor/pull/5) published |
| Non-factory mathematical delegates | 257912.1: 6 failures among 12 | 257912.2: 12 passed | 257912.3: 12 passed | Component only; no official-node count increase |
| Complete cat placement path | 258313.1: 8 failures among 13 | 258313.2: 13 passed | 258313.3: 13 passed | Component only; heterogeneous devices remain rejected without implicit input migration |

Every compute Step used one RTX 4090. Passed components had zero skips and zero fallbacks. The twelve delegate cases cover the original image-window sequence, CPU/CUDA, opposite default/context devices, inverse/counts, and FFT factories. The thirteen concatenation cases cover mixed dtypes, opposite module devices, axis/out, and heterogeneous-device rejection. Frozen-integration component results are distinct from release-tree or default-installation acceptance.

The original case still fails. Step 257912.4 passed startup, processor, physical CUDA residency for all parameters, and original dtype gates, and completed the greeting. In image get_rope_index, the first CPU int32 text-position tensor encountered a mixed-dtype concat destination incorrectly allocated on CUDA. In 258313.4, the destination correctly follows CPU, but a later 3×729 int64 vision-position tensor is on CUDA, so heterogeneous inputs remain rejected. Both failures are retained. Neither grants official L1, independent numerical L2, L4, or complete-node acceptance.

Both original attempts had zero fallbacks and sampled process-memory lower bounds of 22414 MiB each. These context-inclusive samples are neither exact transient peaks nor performance acceptance. Archives contain 66 files/1,244,295 bytes and 70 files/1,307,061 bytes respectively, with every file verified by SHA-256. Raw logs and assets remain outside the repository. See [structured evidence](b-omni-placement-components-20261212.json).
