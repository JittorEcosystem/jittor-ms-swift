# 视觉定位 Notebook CUDA 训练与重载

固定 Notebook 的原训练单元使用 Qwen2.5-VL-7B-Instruct、`AI-ModelScope/coco#2000`、BF16、LoRA rank 8、alpha 32 和有效批量 16。共有 1,980 条训练样本和 20 条验证样本。训练保留原图像上限、原种子和一轮优化计划。 [固定上游 Notebook](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding/zh.ipynb)

训练 Step `245113.0` 完成 **124/124** 次更新和 **2** 次评估，末次 `eval_loss=0.58798456`。第 100 与第 124 步保存了 adapter、优化器、调度器和随机数状态。独立推理 Step `245113.10` 重载第 124 步的 adapter，完成 **20/20** 条推理和 PNG 校验，在 20 条样本上解析出 192 个框。两端实际各用一张 RTX 4090，Jittor 后端回退计数均为 0。 [机器可读回执](grounding-notebook-training-cuda.json)

训练使用记录的 CUDA 12.2 局部运行时，Jittor 主机卸载阈值为 17 GiB。训练 DataLoader 在主进程取数，COCO 预处理串行执行。冻结视觉塔关闭梯度检查点，语言模型保留梯度检查点。CUDA 13 推理环境沿用原验证集、原绘框逻辑和任务局部视觉生成兼容。 [复现入口](../../tools/task_grounding_notebook_cuda/) · [原公开 adapter 推理证据](grounding-notebook-cuda.md)
