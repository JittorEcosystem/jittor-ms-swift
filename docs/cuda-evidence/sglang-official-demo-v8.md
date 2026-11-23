# Official SGLang demo: selected CUDA functional result / SGLang 官方 demo 单卡功能结果

The unchanged [official demo script](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang/demo.sh) ran on one RTX 4090 in Slurm step `200059.0`. The original Qwen2.5-1.5B-Instruct model returned a nonempty streamed reply to `Who are you?`. The script returned 0 and Slurm recorded `COMPLETED 0:0`.

原样执行官方 demo，使用原模型 Qwen2.5-1.5B-Instruct，在单张 RTX 4090 上对 `Who are you?` 生成非空流式回复。脚本退出码为 0，Slurm Step `200059.0` 记录为 `COMPLETED 0:0`。

The same step built and checked the SM89 kernel and imported the SGLang Engine before generation. The isolated environment used CUDA 12.4, PyTorch 2.6.0+cu124, SGLang 0.4.6, sgl-kernel source 0.0.9.post2, Transformers 4.51.1 and compressed-tensors 0.9.3. FlashInfer used its CUDA JIT backend.

同一个 Step 内完成 SM89 kernel 构建、符号校验和 SGLang Engine 导入。隔离环境固定为上述版本，FlashInfer 使用 CUDA JIT 后端。

Earlier step `199525.0` failed because the kernel artifact from a previous job was missing. Step `200055.0` built the kernel, then failed when compressed-tensors 0.15.0.1 imported a Transformers module unavailable in 4.51.1. The successful run used the compatible dependency in an isolated overlay. A Python multiprocessing resource tracker emitted a cleanup error after generation, while both the script and Slurm step exited zero.

早期失败分别来自跨作业临时产物缺失和依赖冲突。通过的复测使用隔离依赖层，生成后 Python 进程资源清理报错，脚本和 Slurm Step 均正常退出。

Scope / 范围：single-GPU demo function only / 仅此单卡 demo 的功能验收。Independent numerical parity, synchronized performance and peak memory were not measured / 未测独立数值对照、同步性能和峰值显存。Raw logs remain outside the repository / 原始日志仓外留存。
