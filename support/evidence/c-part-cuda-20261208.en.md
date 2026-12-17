# Part: original CUDA activation and meta restoration passed

[中文](c-part-cuda-20261208.md) · [English](c-part-cuda-20261208.en.md)

Pinned MS-Swift 4.5.2 ff512877. Native 247126.0 on qh04 and candidate 248458.4 on qh17 each allocated one RTX 4090. Setup/call/teardown pass; each backend executes 11 original CUDA tensor comparisons. Candidate fallback stays zero. Explicit initial, prepared and restored model/input CUDA placement retains original source, precision, algorithm and assertions. Original CPU/meta offload and disk restoration remain active.

The previous candidate failed at the original meta reactivation. Native metadata-only storage and Module moves were implemented in shared Jittor/compat. A further failure showed that inherited dict.update bypassed the parameter registry write-through setter. The shared registry now writes bulk replacements back to Module attributes. Six targeted CPU/CUDA regressions pass at 248458.3 before the official original.

Actual candidate source is `0de4584ce2be7d824ab7494333fec8ecfdf5f335`; declared recipe source is `2656f4954c50a72e751c86ab014083036d97bcd0`. This publishes bounded L1 evidence including original persistence and numerical assertions. Independent raw cross-backend L2 is not established. No optimizer/training/resume L3 or L4 claim is made. Runtime public landing and default-pin acceptance remain open. The full C goal remains unfinished.

`tests/tuners/test_swift_base.py::TestSwift::test_part`

[Evidence / 证据](c-part-cuda-20261208.json) · [CUDA fixture](../../tools/unit_part_cuda/run_meta_restore_diagnostic.py).
