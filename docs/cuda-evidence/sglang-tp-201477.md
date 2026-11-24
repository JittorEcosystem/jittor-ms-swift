# SGLang 官方双卡 TP CUDA 验收 / SGLang official two-GPU CUDA TP validation

固定版 Swift 的官方 `tp.sh` 使用原 Qwen3-8B BF16、张量并行度 2、8192 token 上下文、2048 token 生成上限，以及 Alpaca GPT-4 中文验证集的 2000 条请求。两轮使用同一份本地权重快照和 ModelScope 原 CSV，保留官方中文预处理器与采样设置。每轮用两张 RTX 4090，在各自 Step 内构建、校验并加载 SM89 kernel。

The pinned Swift `tp.sh` used the original BF16 Qwen3-8B, tensor parallel size 2, an 8192-token context, a 2048-token generation limit and 2000 requests from the Chinese Alpaca GPT-4 validation set. Both runs used the same local weight snapshot and original ModelScope CSV with the official Chinese preprocessor and sampling settings. Each run used two RTX 4090 GPUs and built, checked and loaded the SM89 kernel in its own Slurm step.

| 检查 / Check | 结果 / Result |
| --- | --- |
| 原生对照 / Native control | `201433.0 COMPLETED 0:0`, PyTorch 2.6.0+cu124, SGLang 0.4.6, 2000 nonempty responses |
| Jittor | `201477.0 COMPLETED 0:0`, task-local Jittor/compat 2.0.2 + CUDA 13.0, SGLang 0.4.6, 2000 nonempty responses |
| 两个 TP rank / Both TP ranks | Each loaded Qwen3 weight shards. Jittor verified one NCCL library per process, a two-rank CUDA tensor sum and SGLang's Triton KV-index writes on a Jittor tensor. |
| 逐条对照 / Paired comparison | All 2000 prompts, labels and their order matched. Sampled output text matched exactly on 66 of 2000 requests. |

适配使用 SGLang 自带的 Triton attention、标准张量采样、串行调度及 Qwen 标准张量算子。模型张量使用 Jittor NCCL。启动和调度使用作业本地文件 store 做带超时的同步。早期复测隔离了 NCCL 动态库冲突和同进程 TCP store 等待。结束推理后，Python 的资源跟踪器报出清理警告和 `KeyError`，退出码仍为 0。结论覆盖该双卡 TP 配置的完整推理流程和输入一致性。采样文本匹配数仅作为观测记录。

The adapter uses SGLang Triton attention, the standard tensor sampler, serial scheduling and Qwen tensor operators. Model tensors use Jittor NCCL. A job-local file store coordinates startup and scheduler messages with timeouts. Earlier runs isolated an NCCL library conflict and a wait on the in-process TCP store. The Python resource tracker raised a cleanup warning and `KeyError` after inference, with exit code 0. The result covers full inference and input equality on this two-GPU configuration. The sampled text match count is an observation.

复现时将[本次 TP 入口与比较器](sglang-tp-201477/)和[单卡 demo 兼容引导器](sglang-demo-201406/demo_bootstrap.py)所在目录加到 `PYTHONPATH`，把 TP 目录的 `bin` 加到 `PATH`。入口读取 `SGLANG_TP_MODEL`、`SGLANG_TP_DATA`、`SGLANG_TP_SLURM_MASK`、`SGLANG_TP_RESULTS` 和 `SGLANG_TP_ARGUMENTS`。兼容引导器使用单卡证据页所述的 `SGLANG_PYTORCH_FX_PYTREE`。将 `SGLANG_TP_CONTROL_STORE` 指向同节点、作业专用的 SQLite 路径，将 `SGLANG_NCCL_LIBRARY` 和 `LD_PRELOAD` 设为同一 CUDA 13 NCCL 对象，并启用 Jittor 的 NCCL 自动初始化。

For replay, put the directories of the [TP entrypoint and comparator](sglang-tp-201477/) and [demo compatibility bootstrap](sglang-demo-201406/demo_bootstrap.py) on `PYTHONPATH`, and add the TP `bin` directory to `PATH`. The wrapper reads the model, dataset, two-device Slurm mask, result and argument paths from the variables above. Set the FX reference path as in the demo record, give the two ranks a job-local SQLite control store, preload the same CUDA 13 NCCL object recorded by `SGLANG_NCCL_LIBRARY`, and enable Jittor NCCL auto-initialization.

| 证据 / Evidence | SHA-256 |
| --- | --- |
| Official TP script | `6118a18458f6431a944cc5752748e79b4c3874fa8874c64440a2ac1a6fe6387d` |
| Native results | `93d9947ee35538097563199a025eefcc65ae88686934ab742995cbece325e691` |
| Jittor results | `fc5bbdab23576239873fe0d8e31df7521fa4240a8be5b48ee54e480199cdf602` |
| Ordered prompts and labels | `bad9559d926cbdfc6610048bc235a92e2bcbabb18212ec1ef13d9140002e48f7` |
| Jittor same-step preflight | `43501702ed3c89f7ac55349fa68e0ac38451dd56892d3a864c178f09fb5b3bd0` |
| Paired receipt | `c33305b8067e69c6755284287327a810e5cc73ec1999a8cb61ab04887dc266be` |
