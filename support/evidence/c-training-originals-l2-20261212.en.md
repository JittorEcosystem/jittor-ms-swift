# C official training originals: CUDA L2 acceptance and published core binding

- Status: the bounded GPU acceptance and published core binding are verified. Downstream publication is determined by the main commit containing this report and the external C board.
- Upstream: MS-Swift 4.5.2 / `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.
- Runtime: actual base `17197d85732019a0f947324830fb3e249afdf8fd` plus dirty source bundle `702c3349906152bc298a8ae4faec1bdc41bfffcc424593b710f52de896a4f208`. The base is not the repair commit. The scoped CPU qualification is recorded below; the real core repair commit is now supplied and verified.
- Paired structured evidence: [JSON](c-training-originals-l2-20261212.json). Earlier failures and unqualified observers remain retained.

| Official node ID | Current Step / actual device | Independent native reference | Verified scope |
|---|---|---|---|
| `tests/train/test_pt.py::test_pretrain_minimal` | `258905.3` / one RTX 4090, `cuda:0` | `252257.4` | Original assertions; complete two-step training L2/L3, fallback 0 |
| `tests/train/test_sft.py::test_lora_sft_minimal` | `258905.4` / one RTX 4090, `cuda:0` | Training `253685.1`; inference `253806.1` | Original assertions; complete two-step training and original checkpoint inference L2/L3, fallback 0 |

The original Qwen/Qwen2-0.5B model, dataset recipe and max_steps=2 are preserved. The approved matched-capture protocol reuses independent native initial state, actual batches and dropout. Each node covers 336 trainable tensors and 291 base-state entries. Both training summaries report complete=true, training and optimizer steps [1,2], failures=[], and pytest exit 0. Integer token IDs and labels do not have applicable input gradients; no artificial differentiable token inputs were introduced.

A single-threaded NumPy/stdlib audit verified actual archived arrays: all 336 parameters change from the preceding state at each step; all 336 gradients and 672 optimizer moment tensors are finite, and all 336 counters equal 1 then 2 exactly. Actual PT losses are 1.2333197593688965 and 2.1531383991241455; SFT losses are 0.9947755932807922 and 2.081549882888794. L3 is based on the complete state trajectory, not exit status alone or monotonic loss across different batches.

Original SFT inference returns one result, with one prefill and eleven decode calls. All twelve actual inputs, returned vocabulary logits and KV caches pass numerical comparison; matching text is not used as a substitute. Effective generation is greedy (do_sample=false), temperature=1, max_new_tokens=131045, num_beams=1. The saved value 64 is not misreported as the effective configuration, and generation was not shortened.

The approved tolerances remain BF16 rtol=0.016/atol=1e-5 and FP32 rtol=1.3e-6/atol=1e-5; TF32, BF16 reduced precision and Split-K are disabled. Original assertions and prior failures remain intact. The 127 compat and 14 native regressions pass; real K11/L23 dW each matches native bitwise in three repeats. These primitive regressions add no official node credit.

Neither original has a performance assertion or threshold; L4 is source-inapplicable. Existing L1 is reused without increment, and SFT251923.0 L3 remains retained. Registration preserves the original82execution rows and performance records and adds2current rows (84total), C35, global complete204/CUDA103, L1=129/L2=72/L3=4/L4=20. Downstream publication is determined by the main commit containing this evidence.

C's current responsibility is **103 tracking IDs = 33 retained GPU nodes + 2 new GPU L2 nodes + 63 retained host records + 5 official skips**. Acceptance of the 35 applicable GPU scopes is closed; this does not mean all 103 ran on GPU, full-library support, or completed publication.

Raw archive SHA256: 25438974b0c8f7b2610d794eedd59ee214273d211471ae63a0d5d902ac41eac3; 248 files verified. JUnit, training/inference summary and acceptance-receipt hashes are in the JSON. Review when the actual core commit, dirty source, capture protocol, tolerance, model or dependency configuration changes.

## Public reproduction boundary

Both new records have public_reproduction_command=null. The generic public runner enforces the older core4b92e2e735942dc234b80c2c058a1092a4bfe7fb from compatibility.json. It is not certified for this new runtime binding and does not replay the private exact-assets or matched-training/inference capture protocol. It is therefore not presented as a certified reproduction entry for this acceptance. Actual archived pytest commands are retained in the JSON, and private plugins remain explicitly unpublished. This metadata correction does not change original assertions, CUDA device, tolerances or accepted L2/L3, and changes no global pin or public runner.

Source702 (65 files) was revalidated: 67 native helper tests in `258905.1` and 41 Torch/SiLU helper tests in `258905.2` pass; `258905.3/.4` pass both complete L2 originals and all 12 actual SFT inference calls on one RTX 4090. The new archive receives an independent array L3 audit; the earlier `258372` acceptance remains retained, and prior 127 compat / 14 native and K11/L23 results retain their original scope. Publication preparation is based on `b2eba963e9a2b96a84fb7597f330e7e093f4f5d4`; the actual capture downstream base remains `a4dd1ecd16cce0bfc137f757942e59ddbb0f543f`. Bounded source0be CPU qualification is now separately recorded below, retaining host-C++ failures. The core repair commit is now published; old258448 does not certify this release.


The real published core SHA is bound. GPU Job258905 actually tested source702/65files, archive25438974…; release0be/66files is separately bound by three existing-disabled0 AST-equivalent expressions and the original-assert CPU fixture proof, with CUDA/C++ bytes unchanged. No GPU raw evidence is relabelled as an0be execution. Qualified CPU stages on release0be are native259526.1 (98pass/44skip/1xfail), focus259591.1 (159pass/0skip), Torch259591.2 (230pass/1skip), structure259591.4 (1743pass/4skip), and packaging259591.6 (archive checks plus installed outside-source core selftest and core/compat backward). All compute on CPU, not conditional GPU passes. Host C++ Step259591.7 retains2failures before client compilation because the bridge architecture is unavailable in the intentionally CPU-only build. Existing255417.3 ABI14/dispatch7 passes are reused only for the same header and unchanged functions; it is not a full current-b7 execution. The original259068failed smoke, cancelled.45 and KI-TEST-020 remain. Core commit bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721 is bound; no whole-framework-green or default-installation claim is made.


Acceptance registration: published core [bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721](https://github.com/King-Wood-Shen/jittor/commit/bb35b7f56d9d3bbc18c0c55988281c4b8f7b1721) is independently matched to all66release-source files. Two current execution rows are registered, preserving all82historical rows/performance (84total), C35, global complete204/CUDA103, L1=129/L2=72/L3=4/L4=20. Actual GPU source702 is not relabelled as source0be execution. Core publication is complete; downstream publication is verified from the main commit containing this evidence. Default pins and other-group records are unchanged.
