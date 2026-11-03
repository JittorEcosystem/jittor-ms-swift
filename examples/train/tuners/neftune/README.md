# NEFTune CUDA 三步公开训练验收

CUDA-16 按批准的单一代表配置验证官方 NEFTune 训练路径：Qwen2-0.5B、FP32、LoRA rank 8、alpha 5、固定 seed 2026、三个 optimizer steps。使用已缓存模型，不联网下载。

`neftune_acceptance.py` 通过 ms-swift 4.5.2 的 `swift.pipelines.sft_main(argv)` 调用公开 Swift SFT 参数；参数形态对应固定官方 `examples/train/tuners/neftune/train.sh` 的 `swift sft` / `--neftune_noise_alpha`。只在运行进程内包装 Transformers 4.56.2 的 NEFTune hook：candidate 原样调用官方 hook 并记录实际增量；native Torch 先独立验证原生 hook，再将 candidate 实际记录的逐步增量原样回放，供同输入/同 LoRA 初始状态的三步全梯度、参数、AdamW 状态数值对拍。观察器不改变训练损失、优化器、模型实现或持久源码。

通过 `run_cuda16.sbatch` 提交单卡 Slurm 作业；作业调用 `artifacts/cuda-adaptation-board/evidence/CUDA-16/run.sh`，按其中顺序串行执行 candidate 与 oracle，再运行比较器。先完成资源和首 JIT 门禁；具体作业证据保存在 board 的 `evidence/CUDA-16` 与远端 `tasks/CUDA-16/output/<job-id>`。

本结论仅覆盖该模型、精度、单卡公开 SFT 和指定三步；不推及恢复、其他精度、模型族或多卡。
