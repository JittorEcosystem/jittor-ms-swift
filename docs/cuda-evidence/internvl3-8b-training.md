# InternVL3-8B CUDA 训练与重载

[官方 train.sh](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3/train.sh) 使用原模型 OpenGVLab/InternVL3-8B 与原数据 AI-ModelScope/LaTeX_OCR:human_handwrite#20000。实测为 19,987 条训练记录、13 条验证记录，BF16 LoRA，rank 8、alpha 32，有效批量 16，最大长度 4096。

训练使用两张 RTX 4090、ZeRO-3、CPU 参数和优化器卸载，以及兼容层 AdamW。运行时适配覆盖分片加载、梯度重算、图像 token 索引和随机深度。Step 246001.1 在共享空间耗尽后结束，Step 251513.0 从验过的 checkpoint-700 恢复，完成 1,249 步及 25 次评估。最终验证损失为 0.00009005364。

最终 adapter 的 196 个 LoRA B 矩阵均有更新。独立单卡进程重载 checkpoint-1249，在一张原验证图像上生成与参考一致的 LaTeX，通过后端回退计数为零的断言。[机器可读验收记录](internvl3-8b-training.json)

训练和独立重载均通过。作业随后在等待导出时超时，计算节点的临时目录后来已不可用。最终 checkpoint 文件未能导出，验收记录保存了重载结果和文件 SHA-256。
