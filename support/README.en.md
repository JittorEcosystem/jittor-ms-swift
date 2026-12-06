# Support record maintenance

`tasks.json` defines official task names and order. `public-task-summary.json` is the sole public presentation source for the bilingual tables. It contains only device status, verified deduplicated configuration counts, model families, precision, and links to fixed prior public records. Internal execution evidence stays outside this repository. Official source links use the pinned Swift revision in `upstream/lock.json`.

Update the registry first, then run `python tools/check_support.py`, `python tools/support_matrix.py --update`, and `python tools/support_matrix.py`. Scan every file to be uploaded and run the host tests. Do not edit generated pages by hand. Device cells contain only bounded status and coverage; unit coverage counts selected official nodes, while example coverage counts distinct verified configurations. Omit an unverified count.

The first validation section counts only upstream Swift official `tests` cases. Parameterized cases count by collected node, and L1–L4 overlap. CPU/host behavior is separate. Example adaptations, tool contracts, and device probes do not contribute to the unit totals. An upstream source link is an index, not execution evidence. Historic results do not certify current pinned defaults; failures and exclusions remain in task validation sections and fixed prior public records.

<a id="validation-template"></a>

## Previously published records

- [Qwen2.5 self-cognition default-installation CUDA record](evidence/self-cognition-qwen25-default-cuda.md)
- [Qwen2.5 self-cognition candidate CUDA record](evidence/self-cognition-qwen25-candidate-cuda.md)
- [Bounded new special token SFT record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/CUDA-23-new-special-tokens.md)
- [Bounded cached dataset record](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/cached-dataset-runtime.md)
- [Bounded sampler index](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/support/evidence/SAMPLER-SAMPLE-cuda-bounded-20261107.json)
- [Previously published detailed validation](https://github.com/JittorEcosystem/jittor-ms-swift/blob/c8517d65cdc47284eee86c89cbb06a353071625f/docs/validation.en.md)

## B group bounded original tests at the current pin

- [Host parser and ARC original-test record](evidence/b-host-arc-original-20261204.md): two B-owned nodes; the ARC original workflow passed L1 while output equivalence L2 failed.
- [English validation boundary](../docs/validation-b-host-arc-20261204.en.md) · [中文验证边界](../docs/validation-b-host-arc-20261204.md).
