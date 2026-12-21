# InternVL3-9B · Configured CUDA L4

`tests/test_align/test_template/test_vision.py::test_internvl3_9b` · MS-Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`

Step `285209.0` ran PyTorch 2.13.0+cu130 and Jittor 2.0.2 in separate processes in sequence on the same RTX 4090 on cscg-qh04. Both verified the same 25 model files and original cat.png. The run retained Transformers 4.51.3 and the private L2 candidate configuration with `use_flash_attn=False`. Both passed the original assertions. The candidate recorded zero fallbacks.

Each template ran the original `_infer_model` twice for warmup and five times for measurement, with CUDA synchronization before and after each call. All 28 reply digests matched L2.

| Template | Native median (s) | Jittor median (s) | Latency ratio |
|---|---:|---:|---:|
| Swift | 1.881969 | 2.955194 | 1.570267 |
| Jinja | 1.870261 | 2.960520 | 1.582945 |

Peak framework allocations were 20,017,793,024 and 20,003,236,864 bytes respectively, a ratio of 0.999273. Latency and peak memory stayed within the 3× and 2× limits. This result covers only the specified configuration and inputs. The fixed-release full-test count is unchanged.

[L1](b-astra2-internvl3-9b-20261219.en.md) · [L2](b-astra2-internvl3-9b-l2-20261220.en.md) · [JSON](b-astra3-internvl3-9b-l4-20261221.json)
