# 文字识别 Notebook CUDA 验收

使用原 Notebook 的 Qwen2-VL-2B-Instruct、`AI-ModelScope/LaTeX_OCR#20000`、种子 42 和 1% 验证划分。训练保留 BF16、19,800 条训练样本、200 条验证样本、一轮 LoRA、有效批量 16、rank 8 和 alpha 32。训练 Step `244177.0` 完成 **1,238** 次优化更新和 **25** 次验证，末次 `eval_loss=0.14497091`。 [固定上游 Notebook](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

推理 Step `244975.0` 在独立进程重载最终 LoRA checkpoint，按原顺序完成验证集前 **10/10** 条流式 OCR 并保存 10 张可读 PNG。结果中 **3/10** 条在去除空白后与数据参考串一致。预测与参考保留在运行回执中。训练和推理各使用单张 RTX 4090，Jittor 后端回退计数均为 0。 [机器可读回执](ocr-notebook-cuda.json)

兼容调整包括让训练 DataLoader 在主进程取数、复用与输入形状无关的 CUDA 线性路径，以及关闭已冻结视觉塔的梯度检查点。语言模型仍使用梯度检查点。显存失败后从第 100 步的 adapter、优化器、调度器和随机数状态恢复，保留原训练抽样游标。推理按 Swift 规则从请求中剥离数据参考答案，复用任务局部 LoRA 加载和视觉位置兼容。 [复现入口](../../tools/task_ocr_notebook_cuda/)

验收覆盖记录的任务局部运行时和原 Notebook 的训练、检查点重载、十条预测及图片保存。仓外保留完整日志和产物。
