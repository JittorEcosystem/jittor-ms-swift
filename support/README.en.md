# Support record maintenance

`tasks.json` defines official task names and order. `public-task-summary.json` is the sole public presentation source for the bilingual tables. It contains only device status, verified deduplicated configuration counts, model families, precision, and links to fixed prior public records. Internal execution evidence stays outside this repository. Official source links use the pinned Swift revision in `upstream/lock.json`.

Update the registry first, then run `python tools/check_support.py`, `python tools/support_matrix.py --update`, and `python tools/support_matrix.py`. Scan every file to be uploaded and run the host tests. Do not edit generated pages by hand. Device cells contain only bounded status and coverage; unit coverage counts selected official nodes, while example coverage counts distinct verified configurations. Omit an unverified count.

The first validation section counts only upstream Swift official `tests` cases. Parameterized cases count by collected node, and L1–L4 overlap. CPU/host behavior is separate. Example adaptations, tool contracts, and device probes do not contribute to the unit totals. An upstream source link is an index, not execution evidence. Historic results do not certify current pinned defaults; failures and exclusions remain in task validation sections and fixed prior public records.

Hardware promotion requires complete upstream source hashes on both sides, companion versions, core/compat pins, real hardware, zero fallback, full per-node test lifecycles, an independent native Torch reference and numerical assertions. Each required node needs a placement trace with the real device, a positive tensor count, single-process worker scope and a 64-character trace SHA256. The generic runner now uses `unit_evidence.py` to retain actual test tensors, raw JSONL and source hashes. Parent probes, host-only nodes, unmaterialized tensors, observation errors and unobserved workers cannot grant device support. Ascend gates cross-check lifecycles, worker scope, NPU counts and physical residency; the device-side audit verifies raw trace hashes, while CI validates embedded receipts without server-private paths. Distributed cases still require worker-scoped evidence.

<a id="validation-template"></a>

## Previously published records

- [Qwen2.5 self-cognition default-installation CUDA record](evidence/self-cognition-qwen25-default-cuda.md)
- [Qwen2.5 self-cognition candidate CUDA record](evidence/self-cognition-qwen25-candidate-cuda.md)
- [Bounded new special token SFT record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/CUDA-23-new-special-tokens.md)
- [Bounded cached dataset record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/cached-dataset-runtime.md)
- [Bounded sampler index](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)
- [Previously published detailed validation](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.en.md)
