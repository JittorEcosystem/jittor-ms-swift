# ReFT resume on one RTX 4090 / 单卡 RTX 4090 ReFT 续训

[Full-epoch receipt / 整轮回执](reft-201194.md) · [Resume receipt / 续训回执](reft-resume-214806.json) · [Reproduction / 复现入口](../../tools/task_reft_cuda/run.sh)

The pinned `train.sh` uses Qwen2.5-7B-Instruct in BF16 and
`swift/self-cognition#1000`, with rank-4 LoReFT on all 28 decoder layers.
Step `201194.0` covers the full epoch, 1,000 paired microbatches, all 63
updates, and a fresh-process adapter reload. The new runs cover training
continuation from checkpoint 1 under the same two-update schedule.

固定的 `train.sh` 使用 Qwen2.5-7B-Instruct BF16、`swift/self-cognition#1000`
及全部 28 层 rank-4 LoReFT。整轮作业 `201194.0` 已覆盖 1,000 个对照微批、
63 步更新及独立进程 adapter 重载。本次补验同一两步调度下从 checkpoint 1 续训。

Swift already loads the ReFT adapter before handing control to
Transformers. The inference artifact exports the effective rotation,
while AdamW moments refer to the original Householder coordinates. The
task launcher persists those coordinates in a separate training sidecar
and restores them in the original parametrization before the trainer
loads AdamW and the scheduler. A local FP64 reduction yields matching
rotation values before casting back to the original dtype.

Swift 在交给 Transformers 前已加载 ReFT adapter。推理产物保存有效旋转，
AdamW 状态对应原始 Householder 坐标。任务入口把坐标另存为训练辅助文件，
在训练器装载 AdamW 和调度器前恢复到原参数化中。Jittor 的局部旋转归约用
FP64，计算后转回原 dtype。

The native pair in `214754` had identical losses and final AdamW moments.
Jittor `214806.0` exited zero. Before its first resumed forward, 28 layer
fingerprints matched the uninterrupted run `214783` byte for byte, and all
84 AdamW slots and the scheduler matched the saved step-1 state exactly.
The final 16 microbatches matched native input IDs, labels, attention
masks and optimizer position. The maximum resumed loss delta to PyTorch
was 0.01813087, within the established epoch tolerances (atol and rtol 0.02).

原生 `214754` 的续训损失和最终 AdamW moment 与连续训练一致。
Jittor `214806.0` 退出零。首次续训前向前，28 层状态指纹与连续训练
`214783` 逐位相同，84 组 AdamW 状态与调度器精确匹配 checkpoint 1。
续训 16 个微批的输入、标签、掩码和步数与 PyTorch 一致，loss 最大绝对差
0.01813087，满足已有整轮阈值（atol、rtol 均为 0.02）。

The Jittor uninterrupted and resumed losses differ by up to 0.00568181,
which exceeds the separate 0.002 same-backend diagnostic. The CUDA
deterministic-policy probe was rejected by the pinned backend. Acceptance
covers the selected patched stack, exact checkpoint restoration and the
established PyTorch comparison. The unpatched default stack, longer
resume trajectories and performance remain outside this result.

Jittor 连续与续训的 loss 最大差为 0.00568181，超过另设的同后端
0.002 严格诊断阈值。锁定的 CUDA 后端拒绝了确定性策略探测。
本次验收范围为所测补丁栈、精确状态恢复及既有 PyTorch 数值门槛。
未打补丁的默认栈、长程续训轨迹和性能未验收。
