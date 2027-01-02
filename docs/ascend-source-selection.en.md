# Ascend source selection and controlled review

The public dependency pins Core `ece4bfbc`. Compare its Git tree and all 3,472 archive files with the source identity, using `507742d6` as the previous public baseline. The public delta covers 253 paths, six overlapping the 23 vendor recipe files. The separate vendor check verifies the Git bundle, prerequisite ancestry, tree and all 23 SHA-256 digests. [selection-v2.json](../support/ascend-source-audit/selection-v2.json) records the file-level comparison. The [initial audit](../support/ascend-source-audit/initial-v1.json) retains its original scope. Selection of this explicit recipe establishes neither equivalence between the two Core trees nor device acceptance.

## Two scopes of historical verification

Run `python tools/check_support.py` in a regular checkout to check the source inventory, preserved results and pinned v2 review. An independent readback of three originals produced the reviewed lengths, SHA-256 digests, older host counts, failed process and cleanup status, stdout path digest and test summary. The command explicitly reports that this run did not open the controlled originals.

The public history replaces three local paths with their digests. The marker uses `public_results_sha256` for this copy and retains `historical_results_sha256` for the original archive. Controlled readback requires the original files.

Authorized reviewers can run `python tools/check_support.py --require-originals --evidence-root "$DIR"` or set `JITTOR_MS_SWIFT_EVIDENCE_ROOT`. The directory must contain `historical-support-results-7dd.json`, `host-pytest/actual-process.json` and `host-pytest/stdout`. Selecting a directory always verifies all three original files. Missing, replaced or altered evidence fails verification. With v2, requesting originals without a directory also fails. Legacy v1 markers still require the original files. Keep originals, logs and credentials out of the repository.

Both checks preserve the old failed attempt. The current source remains pending with zero verified passes in `support/source-qualification.json`. Capture new execution and source identities separately.
