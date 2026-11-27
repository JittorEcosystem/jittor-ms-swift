# Phi-4 多模态 Tuner 训练 / Phi-4 multimodal tuner training

[官方入口 / Official recipe](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins/tuner_phi4_mm.sh)
使用 `LLM-Research/Phi-4-multimodal-instruct`、`AI-ModelScope/LaTeX_OCR:human_handwrite#20000`、
BF16、DummyTuner、16 次梯度累积和 4 个数据加载 worker，在单张 RTX 4090 上训练。

The recipe uses the official Phi-4 multimodal model and handwritten LaTeX OCR
dataset on one RTX 4090 with BF16, DummyTuner, 16 microbatches per update and
four data-loading workers.

- 固定输入 / Fixed inputs. `206746.0` used the same frozen batch and deterministic FlashAttention backward on both runtimes. The loss and sampled logits matched, and all 32 selected gradients and AdamW updates passed the frozen contract. Two native runs with default FlashAttention scheduling had 28 update tensors above the same tolerance. [Numerical receipt](phi4-tuner-cuda13/paired-numerics.json)
- 显存 / CUDA memory. The standalone probes cover gradient clipping, upload and fetch cache reclamation, BF16 argmax, FP32 cross entropy, checkpoint export and the vocabulary slice backward. [GPU probe receipt](phi4-tuner-cuda13/cuda-probes.json)
- 续训 / Resume. A fresh process in `207323.0` loaded checkpoint 2, restored 256 optimizer states and scheduler epoch 2, and advanced to step 3. The 48 parameter, gradient and update samples passed the uninterrupted-training comparison. [Resume receipt](phi4-tuner-cuda13/resume.json)
- 全量验收 / Full acceptance. PyTorch 作业 `202580.0` 完成 1249 步。Jittor 作业 `207339.0` 从已校验的 checkpoint-200 恢复并完成 1249 步，两侧最终评估均达标。Jittor 使用官方 FlashAttention CUDA 后端，fallback 为 0。固定输入对照所用源码与最终补丁的差异限于分配器的空闲缓存策略。 [Acceptance receipt](phi4-tuner-cuda13/acceptance.json), [checkpoint-1249 hashes](phi4-tuner-cuda13/checkpoint-1249.sha256)
- 复现 / Replay. Verify the model and dataset manifests and apply the pinned source patches. [Runner](../../tools/task_train_plugins/README.en.md), [model hashes](phi4-tuner-cuda13/model.sha256), [dataset hashes](phi4-tuner-cuda13/dataset.sha256), [Swift patch](phi4-tuner-cuda13/swift.patch), [Jittor patch](phi4-tuner-cuda13/jittor.patch)

| 指标 / Metric | PyTorch | Jittor |
|---|---:|---:|
| 最终评估 loss / Final eval loss | 0.01889472 | 0.01505868 |
| 最终评估 token accuracy / Final eval token accuracy | 98.9873% | 99.4937% |
| 训练日志显存峰值 / Reported peak GPU memory | 22.93 GiB | 21.51 GiB |
| 第 800 至 1200 步区间 / Observed steps 800–1200 | 5.71 s/step | 14.88 s/step |

The native epoch used job `202580.0`. Jittor saved checkpoint 200 in
`207091.0` and completed step 1249 in `207339.0` after resuming from it.
Both final evaluations met the frozen thresholds. The numerical probe used
the same computation with the preceding allocator policy. The final source
adds a CUDA segment reuse policy and a bound on idle pinned host staging.
The observed timing includes evaluation and checkpoint activity.

## 环境 / Environment

Jittor 基线为 `01d73a11c96e563519a03492720544fbce0eea33`，PyTorch 对照为
`2.11.0+cu130`。两侧使用 Python 3.11.15、Transformers 4.48.2、Tokenizers 0.21.4、
Accelerate 1.10.1、Datasets 3.6.0、ModelScope 1.40.2、PEFT 0.17.1、
Safetensors 0.8.0 和 FlashAttention 2.8.3。Jittor 的 CUDA 工具链为 NVCC 13.0.88、
CUDA Runtime 13.0.96、cuBLAS 13.1.0、cuDNN 9.19.0.56，编译目标为 `sm_89`。

The Jittor base is `01d73a11c96e563519a03492720544fbce0eea33`. The independent
PyTorch reference is `2.11.0+cu130`. Both runtimes use Python 3.11.15,
Transformers 4.48.2, Tokenizers 0.21.4, Accelerate 1.10.1, Datasets 3.6.0,
ModelScope 1.40.2, PEFT 0.17.1, Safetensors 0.8.0 and FlashAttention 2.8.3.
The Jittor CUDA toolchain uses NVCC 13.0.88, CUDA Runtime 13.0.96,
cuBLAS 13.1.0 and cuDNN 9.19.0.56 for `sm_89`.
