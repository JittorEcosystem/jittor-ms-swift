# Development and maintenance

[中文](development.md) · [README](../README.en.md)

Classify failures first: generic computation belongs in Jittor, public Torch semantics in compat, and only Swift-private failures justify an adapter. That set is currently empty. `jittor_ms_swift` checks recipe versions; it registers no module patch and does not replace training loops.

```bash
python tools/run_host_tests.py
python tools/upstream_inventory.py
python tools/check_support.py
python tools/support_matrix.py
python -m build --outdir "$STATE/artifacts"
python tools/check_package.py --artifacts "$STATE/artifacts"
```

On upgrade, import unchanged tests/Swift source, license and source tree from a clean pinned official commit, then review lock/catalog/scope changes. Exact file sets must match; never refresh hashes merely to hide tampering. New capabilities start unverified; disappearing or provenance-changing accepted entries require explicit review. CI checks missing rows, bilingual generation, negative controls and packaging.

Keep registry denominators separate. Support requires real source/version/device-matched independent oracle evidence. Untested features remain unverified. Raw outputs, logs, models and caches stay in external state directories; no dated report trees are committed. Serialize first JIT and separate test/benchmark caches.

The [main report](https://github.com/Jittor/jittor/blob/0a23c2410cf3571e15200466b4caf4019f90d8cf/docs/results/2026-10-15-swift-trainer-installed-source.md) is historical, never relabeled as current acceptance. Recipe/source changes, Torch semantics, trainer selection and hardware changes trigger revalidation.
