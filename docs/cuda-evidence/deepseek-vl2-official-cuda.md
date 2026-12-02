# DeepSeek-VL2 Tiny CUDA 验收

固定 Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` 的 `examples/models/deepseek_vl2/train.sh` 使用 `deepseek-ai/deepseek-vl2-tiny`、LaTeX OCR 手写子集和单张 RTX 4090，训练 BF16 LoRA，冻结视觉编码器和对齐层。原生环境使用 PyTorch 2.11.0+cu130，双方使用 Transformers 4.41.2 和 PEFT 0.11.1。

原生 `221762.0`（cscg-qh06）与 Jittor `223822.0`（cscg-qh09）均以 `0:0` 完成三步短程训练、13 样本评估和 checkpoint 保存。双方使用同一份初始 LoRA 权重和原生采样顺序，48 个微批次的图像、token、标签及掩码摘要完全一致。三步的 4,392 个 LoRA 梯度张量名称一致。固定样本的梯度方向余弦为 0.9722–0.9800，非零参数更新方向余弦为 0.9017–0.9143。第一个优化步的学习率为零，双方更新均为零。候选采样检查的冻结参数保持不变。

候选保留官方脚本的 worker 参数，批次整理在训练线程上串行完成，以避开兼容层后台线程共享 CUDA 运行状态的问题。SigLIP 注意力由 Jittor FlashAttention 执行，入口按 BF16 转换，输出放回输入设备。Softmax 反传统一向量加载的数据类型，关闭自动图重放和临时输入复用以规避观测到的索引错误。

## 完整训练与独立重载

完整训练 `223823.0`（cscg-qh09）在单张 RTX 4090 上完成官方一轮训练的 1,249 次优化器更新，25 次评估的损失均为有限值。末步评估损失为 0.03508350，最终 LoRA checkpoint 已归档。合并作业在随后独立推理的停止条件处因布尔掩码类型失败，调度器退出码为 `1:0`。

修复掩码初始化后，`231253.0`（cscg-qh06）在单张 RTX 4090 上独立加载该 checkpoint，产出 8 条非空图文预测，以 `0:0` 退出。回执记录 checkpoint 和预测文件的 SHA-256 摘要。

[机器可读验收回执](deepseek-vl2-official-cuda.json)

## 复现

准备固定版本的 Swift、官方 DeepSeek-VL2 源码和 Tiny 权重，摘要见验收回执。原生对照使用 PyTorch 2.11.0+cu130、Torchvision 0.26.0+cu130、FlashAttention 2.8.3 及 xFormers 0.0.36。候选使用独立的 Jittor 2.0.2 CUDA 13 环境和任务兼容补丁。候选需安装 TensorBoardX 2.6.4，使用实际的日志写入器。

在候选的暂存环境运行 `bash apply-runtime.sh STAGED_SITE_PACKAGES JITTOR_SOURCE`。在优先的 Python 路径准备 `xformers/__init__.py` 和 `xformers/ops.py`，后者使用本目录的 `xformers_jittor.py`。将 `backend_fallback=error`、`JT_ASYNC_EXECUTION=0`、`auto_graph_replay=0` 和 `reuse_dying_inputs=0` 设在候选进程，使用官方 CUDA FlashAttention 源码，编译 BF16 的 64、72、96 和 128 维内核。

在独立输出目录执行 `bash run-official.sh SWIFT_CHECKOUT MODEL_DIR DEEPSEEK_VL2_CHECKOUT`，沿用官方训练参数。短程对照通过 `DSVL2_PROBE_PLUGIN` 加载 `parity.py`，原生与候选共用 `DSVL2_INITIAL`，分别设置 `DSVL2_RUNTIME=native` 或 `jittor` 和各自的 `DSVL2_TRACE` 路径。运行 `compare-parity.py NATIVE_TRACE JITTOR_TRACE` 核对输入和数值。最后使用同精度的 Swift 推理进程加载训练产物，对 `AI-ModelScope/LaTeX_OCR:human_handwrite#8` 保存预测并执行 `check-reload.py`。

重载前运行 `python patch-stopping.py STAGED_SITE_PACKAGES`，为生成停止条件显式创建布尔掩码。解包最终 checkpoint 后，使用以下参数执行独立推理。

    python -m swift.cli.main infer --model "$MODEL_DIR" --model_type deepseek_vl2 \
      --local_repo_path "$DEEPSEEK_VL2_CHECKOUT" --adapters "$FINAL_ADAPTER" \
      --torch_dtype bfloat16 --val_dataset 'AI-ModelScope/LaTeX_OCR:human_handwrite#8' \
      --max_new_tokens 128 --result_path "$PREDICTIONS"

[复现工具](../../tools/task_deepseek_vl2_cuda) · [固定版本训练入口](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2/train.sh)
