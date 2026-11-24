# SGLang 官方单卡 demo CUDA 验收 / SGLang official single-GPU CUDA demo validation

Slurm Step `201406.0` 在一张 RTX 4090 上运行固定版 Swift 的官方 `examples/infer/sglang/demo.sh`。同一步内为 SM89 构建 `sgl-kernel 0.0.9.post2`，验证 `cutlass_mla_decode` 符号，并确认实际加载的 Python 包与 `common_ops` 来自该 Step 的构建目录。预检创建了 Jittor CUDA 张量并导入 SGLang Engine。原 Qwen2.5-1.5B-Instruct BF16 模型对 `Who are you?` 生成非空流式回复，脚本和 Slurm Step 均退出 `0`。原生对照见 [PyTorch 单卡结果](sglang-official-demo-v8.md)。

Slurm step `201406.0` ran the pinned Swift `examples/infer/sglang/demo.sh` on one RTX 4090. The same step built `sgl-kernel 0.0.9.post2` for SM89, checked the `cutlass_mla_decode` symbol and verified the loaded package and `common_ops` came from that step's build directory. The preflight created a Jittor CUDA tensor and imported the SGLang Engine. The original BF16 Qwen2.5-1.5B-Instruct model returned a nonempty streamed response to `Who are you?`. The script and Slurm step both exited `0`. The independent control is the [single-GPU PyTorch run](sglang-official-demo-v8.md).

| 检查 / Check | 结果 / Result |
| --- | --- |
| Runtime | Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`, Jittor/compat 2.0.2 (task-local CUDA 13.0 build), SGLang 0.4.6, Transformers 4.51.1 |
| Script | Original Qwen model, interactive streaming, max new tokens 2048 |
| Stream excerpt | “I am Qwen, a large language model created by Alibaba Cloud.” |
| Slurm | `201406.0 COMPLETED 0:0` |

适配入口启用 SGLang 的 `torch_native` attention、`pytorch` 采样与串行调度，通过 Jittor 张量执行 SGLang 的 RMSNorm、SwiGLU 和 RoPE 标准实现。原生扩展仍在同 Step 构建、校验与加载。结束推理后，Python 的 `multiprocessing.resource_tracker` 报出清理警告和 `KeyError`，退出码仍为 0。结论覆盖单卡 `demo.sh` 的这一适配配置，双卡 TP 与仓库默认依赖栈的端到端验收各有独立范围。

The adapter selects SGLang's `torch_native` attention, `pytorch` sampling and serial scheduling. SGLang's tensor implementations of RMSNorm, SwiGLU and RoPE run on Jittor tensors. The compiled extension was built, checked and loaded in the same step. Python's multiprocessing resource tracker raised a cleanup warning and `KeyError` after the inference completed, with exit code 0. This evidence covers the adapted single-GPU demo configuration. Dual-GPU TP and the default dependency stack have separate acceptance scopes.

[适配入口 / Adapter entrypoint](sglang-demo-201406/demo_bootstrap.py) 将集群专用的文件路径参数化为 `SGLANG_PYTORCH_FX_PYTREE`。Set this to `torch/fx/_pytree.py` in the pinned PyTorch 2.6.0 reference environment. With the Jittor torch shim and same-step kernel overlay on the Python path, place a `swift` wrapper calling `python -m demo_bootstrap "$@"` on `PATH` and execute the unchanged official script.

| 证据 / Evidence | SHA-256 |
| --- | --- |
| Same-step preflight | `ebd5aff2c7cd321e34b43df79027158729f76d0ba0e524a42e59510faa11dd2b` |
| Stream stdout | `ea559faf24668f280035c1268e4ff2ecda3476d31c445425ebe959c96eb04d55` |
| Runtime stderr | `c93f70869739dab48d4b21ad2fd6fdf1e5e00b60f33cbb7a19a878f83850e716` |
| Symbol record | `b64b6b0a3fad0a4cfcc20fffa21dbf45aef05c626a3924f6ddc841e1c0f1060e` |
| Executed adapter before path parameterization | `de4666b0291f3d3968c009b2f2cd504b762c94c3a7c6912b0ff15281592dbcbd` |
