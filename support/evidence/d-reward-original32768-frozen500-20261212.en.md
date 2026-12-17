# Reward original 32768 export and frozen 500 acceptance

At pinned upstream `ff512877`, `tests/export/test_quant.py::test_reward_model` passes the original 32768-token/256-sample export and unchanged frozen 500 artifact-quality budget under the recorded D-private CUDA profile. All 20 applicable GPU nodes in the current D assignment are complete; the 5 CPU-only nodes retain earlier records without retesting.

| Stage | Actual Step | Program GPUs | Result |
|---|---|---:|---|
| Reused Native original export | 251902.0 | 1 RTX 4090 | Original function passed |
| Candidate original export | 257117.0 | 1 RTX 4090 | 1 passed; 24 layers; 144 full32768 forwards; zero fallback |
| Reused Native frozen scores | 251948.0 | 1 RTX 4090 | Original500-pair scores reused |
| Independent reload of new candidate export | 257117.1 | 1 RTX 4090 | 1000 CUDA forwards; 51 CUDA parameter tensors |
| Archive transfer | 257117.2 | 0 | All member sizes and SHA values verified |

Both 500-pair score files have the same SHA. Candidate and Native accuracy are 0.714, delta 0, paired-bootstrap95% interval [0,0], and margin Spearman 1.0. The original limits remain lower bound ≥ -0.02 and Spearman ≥ 0.95. An independent qh00 audit recomputes the metrics and reads back every archive member: all 531 tensor payloads match Native bitwise, including 120 each of qweight, scales, qzeros, and g_idx. Complete safetensors files have different hashes because serialization headers and metadata differ; file-wide identity is not claimed, and bitwise identity is not an added acceptance threshold.

The first differences came from SLEEF versus system powf for CPU FP32 vector pow, and a different attention accumulation path with identical Q/K/V. The opt-in job adapter uses official SLEEF 3.8 with AVX2/FMA or AVX512 dispatch, plus an independent CUDA C ABI around the ATen 2.11 Efficient Attention/CUTLASS template. Candidate math does not call the Torch Tensor runtime. This repair preserves the recorded model source, inputs, precision, length, calibration count, search and assertions. All 13 actual-model full-shape component records match bitwise ; 57 existing SiLU guards are reused on unchanged source.

The stable GPU UUID is `GPU-24010707-f9cc-f070-5393-02447b5c317e`: Slurm ordinal 6, nvidia-smi index 5, logical cuda:0. The replay manifest records the complete private-core source snapshot and prerequisites. Default installation is not certified. L3 is inapplicable; no L4 or performance claim is added.

Earlier bounded 8192 outcomes and original 32768 quality failures remain historical records. Full home quota interrupted console-progress updates; read-only loop samples, 144-forward terminal evidence,JUnit and completed Slurm steps confirm continued successful execution. Only regenerable D compilation caches were losslessly archived. New model copies remain in qh06/qh00 node-local scratch; persistent home/repository records retain verification evidence without describing scratch as durable model storage.

[Structured acceptance](d-reward-original 32768-frozen 500-20261212.json) · [Raw metadata and replay manifest](../replay/D-reward-original 32768-20261212/manifest.json)
