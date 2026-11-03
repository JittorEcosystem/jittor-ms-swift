# Reusable historical assets

This directory retains **46 screened asset groups and 475 source snapshots**: 394 from historical CUDA work and 81 from historical Ascend work. They cover launch settings, data fixtures, collectors, comparators, checkpoint recovery, optimizers and reproductions for core issues.

- [`catalog.json`](catalog.json) groups retained results, reusable parts, source versions, evidence hashes and limitations by function.
- [`scripts.json`](scripts.json) records each file's origin, asset groups, size and SHA256.
- `scripts/<origin device>/` preserves the original source bytes with a `.source` suffix. Test discovery and training entry points do not execute these snapshots automatically.

Select an asset group, then inspect its referenced sources. Preserve the original initialization, samples, observations and comparison boundaries; check dependencies, source revision, paths and target device before adapting a selected asset. Exercise only new or changed mechanisms instead of repeating unchanged passing experiments. Other-device sources provide reusable structure and reference methods, not CUDA acceptance.

Core operators and public Torch semantics remain owned by Jittor/compat. This directory preserves reproductions, collection tools and provenance without registering new private Swift implementations. Apply core fixes through a fixed commit in the appropriate repository.

Raw logs, arrays, model weights and caches remain in the external evidence archive. Completed results are in the repository's [validation records](../../../docs/validation.en.md). Asset counts are not counts of accepted tasks.

[Additional Ascend direct-reuse bundle](../ascend-direct-reuse/README.en.md): eight bounded groups, 19 official tasks and additional source snapshots. Counts for this original directory remain unchanged.
