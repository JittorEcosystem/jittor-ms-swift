# Official LMDeploy CUDA validation

The examples use ms-swift commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`. Both cases keep the original models, data, sample counts, topology and generation parameters. The launcher adds the result path. LMDeploy TurboMind performs token generation. The task uses a staged Jittor 2.0.2 CUDA runtime and disables backend fallback.

## Batch DDP

`batch_ddp.sh` uses Qwen2.5-1.5B-Instruct, BF16, four RTX 4090 GPUs and the original Chinese Alpaca inputs. LMDeploy is 0.9.2.post1. The native control uses PyTorch 2.7.1+cu126. Both CUDA runs return 1,000 predictions, with 250 per rank and identical ordered inputs. The official generation settings sample independently. The response strings match in 31 cases.

On four fixed original prompts, the independent PyTorch CUDA control and the candidate match all prompt token IDs and first generated token IDs. The native and Jittor-assisted TurboMind runs match the returned token sequences and log probabilities. The maximum absolute first-token log-probability difference between the independent PyTorch CUDA implementation and the candidate is about 0.332.

## MLLM TP

`mllm_tp.sh` uses InternVL2.5-1B, two RTX 4090 GPUs, TP=2, vision batch size 8 and the original 1,000 CAPTCHA samples. LMDeploy is 0.8.0. The independent CUDA baseline uses PyTorch 2.6.0+cu126 for vision encoding and TurboMind for TP=2 generation. The candidate runs the FP16 vision encoder in a Jittor CUDA subprocess and hands CPU feature arrays to the official TurboMind decoder. Preprocessing matches the native Torchvision outputs element for element for four original images and 20 tiles.

Both runs return 1,000 nonempty predictions in the same image and prompt order. The case-insensitive CAPTCHA label occurrence check matches 780 of 1,000 candidate responses and 802 of 1,000 native responses. The response strings match in 28 cases. Label occurrence is an auxiliary diagnostic for independently sampled answers.

## Slurm runs

| Run | Step ID | Node | RTX 4090 GPUs | Exit |
|---|---|---|---:|---|
| Text native | `216014.0` | cscg-qh04 | 4 | `0:0` |
| Text candidate | `216085.0` | cscg-qh08 | 4 | `0:0` |
| Text first-token comparison | `216277.0` | cscg-qh04 | 1 | `0:0` |
| Vision native | `216257.0` | cscg-qh06 | 2 | `0:0` |
| Vision candidate | `216521.0` | cscg-qh06 | 2 | `0:0` |

## Runtime setup

Use separate installations for LMDeploy 0.9.2.post1 and 0.8.0, plus an independent native environment for each reference. Run the original scripts from a directory containing the original staged model paths from the script. The source checksums and data IDs are in the [acceptance receipt](lmdeploy-official-cuda.json). The Jittor CUDA 13 source bundle is identified by its digest in the receipt. [Related runtime and build configuration](qwen3-vl-training-4090.md)

For the four-GPU case, apply `text-site.patch` at the root of a private copy of the LMDeploy 0.9.2.post1 `site-packages`. It scopes dynamic symbol resolution to the TurboMind extension import and adapts the extension's DLPack output to the Jittor tensor importer. Launch `run-official.sh SWIFT_CHECKOUT batch_ddp RESULT_JSONL` from the Jittor shim environment with `backend_fallback=error` and `async_execution=0`.

For the two-GPU case, apply `vision-site.patch` at the root of a private copy of the LMDeploy 0.8.0 `site-packages` and `vision-model.patch` in the staged InternVL2.5-1B model directory. Both patches use strip level 1. The model patch retains the learned position grid when its dimensions already match the input tiles. The candidate preserves the official per-request limit of eight images and bounds vision memory by processing independent tiles in sequence, assembling them in their original order.

Launch `run-vision-bridge.sh SWIFT_CHECKOUT RESULT_JSONL` from the CUDA 12.6 native LMDeploy 0.8.0 environment. Set `LMDEPLOY_VISION_BRIDGE_PYTHON`, `LMDEPLOY_JITTOR_PYTHONPATH` and `LMDEPLOY_JITTOR_LIBRARIES` to the isolated CUDA 13 Jittor worker interpreter, module search path and library search path. The worker path includes the patched LMDeploy package. Launch the two native controls with the unmodified environments and `run-official.sh`. The comparison tools expect the native JSONL first and candidate JSONL second.

[Task-local runner, patch files and comparison scripts](../../tools/task_lmdeploy_cuda)

[Official ms-swift LMDeploy examples](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)
