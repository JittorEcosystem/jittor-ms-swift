# Bounded DC original component-test completion

The B131 responsibility scope for pinned MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` is unchanged. This record covers original framework component tests, not additional official Swift node acceptance. Job `262624` COMPLETED in 10m56s; all nine tests below ran in Step `262624.0` on one RTX 4090. Original JUnit reports 9 passed, 0 skipped, 0 failures and 0 errors. The backend fallback counter was zero after each group.

| Original test group | Original JUnit | Bounded coverage |
|---|---|---|
| Torch compatibility construction and image boundaries | 6 passed / 0 skipped | Three LayerNorm construction-dtype cases, two image-antialias cases, and one host-image-decode/device-byte-rejection case under a CUDA context. |
| Native Jittor LayerNorm | 2 passed / 0 skipped | TorchFacade inactive and torch absent; BF16 repeatability and the existing double-arithmetic path for extreme inputs. This is not an independent PyTorch comparison. |
| FA2 BF16 head64 forward and backward | 1 passed / 0 skipped | Original `[1,2,8,64]` inputs, SDPA output and Q/K/V gradients against the original independent NumPy reference, retaining `atol=.03, rtol=.03`, hits≥1 and empty misses. |

The candidate is unpublished private integration tree `dc1870a50a69fe6df7e55cf8f96c2f7135e41aeb`; the loaded core SHA256 is `746f2f652326253c162ed010d5f4ca70d84a54a403cc80c95eeb6ad74c7fbdd5`. The tree is not an installable commit. The five original test-file hashes, exact node IDs, original JUnit/log/derived-receipt hashes and source admission evidence are recorded in [structured evidence](b-dc-missing-components-20261214.json). Original assertions remain unchanged.

The native Jittor LayerNorm repeatability test covers four sizes, tensor/scalar affine and four runs per configuration against an independent NumPy FP64 reference at the original `.01/.01` tolerance. The extreme-input test retains finite BF16 output and its original tolerance. The test's double-fallback name denotes the existing arithmetic path, distinct from the backend fallback counter.

The explicit SRC route precedes MODULE in the original FA2 test, so it rebuilt from the current source and passed in 532.903 pytest seconds. This is neither old-ELF reuse nor L4 performance acceptance. A full cache-tar member audit found no ordinary `torch_extensions`/metadata/shared_objects members. This record therefore states only that the original test passed: **the current runtime ELF and build metadata are not claimed preserved, and cache reuse is not certified**. The runtime ELF and bridge were not preserved. Subsequent same-node archival Step `262663.0` could not see the original runtime build directory and did not recover these assets; recovery is not guaranteed. Any future fresh build must archive its runtime artifacts before its allocation ends. This does not certify external PyTorch flash_attn, other heads/dtypes, all-kernel strict math or whole-model training.

| Exact original node ID |
|---|
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_default_dtype_and_independent_forward` |
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_explicit_dtype_overrides_default` |
| `compat/tests/torch/test_layer_norm_construction_dtype.py::TestLayerNormConstructionCUDA::test_checkpoint_copy_keeps_bf16_parameters` |
| `compat/tests/torch/test_image_antialias_cuda_contract.py::test_interpolate_bilinear_antialias_keeps_edge_contributions` |
| `compat/tests/torch/test_image_antialias_cuda_contract.py::test_torchvision_functional_resize_uint8_antialias` |
| `compat/tests/torch/test_torchvision_image_io.py::TestTorchvisionImageIO::test_cuda_context_keeps_host_decode_and_rejects_device_bytes` |
| `tests/backends/cuda/test_layer_norm_inference.py::TestLayerNormInference::test_bfloat16_functional_inference_is_repeatable` |
| `tests/backends/cuda/test_layer_norm_inference.py::TestLayerNormInference::test_bfloat16_affine_extremes_preserve_double_fallback` |
| `compat/tests/torch/test_torch_compat_attention.py::TestSDPA::test_sdpa_native_flash_attn_backward_hdim64_bf16_cuda` |

The execution owner performed two full per-file SHA reads over 35 archive members. The local independent check reverified 25 retrieved originals and does not claim a complete mirror. Archive-manifest SHA256: `7f9f84426c59a3b34fcb6a44636acfceed912a17168b809a5fb4558a3b6af90c`. Raw logs, cache and build assets remain outside the repository. No L1/L2/L3/L4, complete-node or source-inventory count increases; default dependency pins, uncertified default installation, blocked stock baseline and existing failures remain unchanged. This publication adds no public product change and does not certify the entire DC tree or release readiness of the core.
