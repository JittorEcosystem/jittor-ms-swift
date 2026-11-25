# Qwen3 reasoning parser on CUDA / Qwen3 CUDA 推理输出解析

The pinned [official MS-Swift example](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py) completed on one RTX 4090 using the [Jittor CUDA adapter commit](https://github.com/King-Wood-Shen/jittor/commit/77f8514f7f355cf436d64ea531a37791dc9f29fd). Step `201834.0` exited successfully. Independent native PyTorch 2.8.0 / vLLM 0.11.0 step `201791.0` used the same verified model files.

固定版本的官方示例通过 Jittor CUDA adapter 在单张 RTX 4090 上完成，作业步骤为 `201834.0`。独立原生 PyTorch 2.8.0 / vLLM 0.11.0 对照为 `201791.0`，两边模型文件哈希一致。

| Acceptance v2 / 验收维度 | Result / 结果 |
|---|---|
| Workflow / 功能流程 | Pass / 通过。5 process audits, zero Jittor backend fallbacks, 2,642 decoder forwards, 7,902 Jittor CUDA Graph replays. 5 个进程审计、Jittor 算子回退 0、2,642 次解码前向、7,902 次 CUDA Graph 重放。 |
| Task quality / 任务质量 | Pass / 通过。Both backends separated reasoning from the final answer, returned 9.8 with a stop reason, and streamed 42 to completion. 两端均分开输出推理和答案，非流式答 9.8 并正常终止，流式答 42 并完成。 |
| Training and resume / 训练与恢复 | Stateless inference, not applicable / 无状态推理，不适用。 |
| Performance / 性能 | Not measured / 未做独立性能验收。 |

The sampler uses vLLM's Torch API implementation when FlashInfer is unavailable. In the candidate process that API belongs to Jittor. This dispatch is distinct from the measured Jittor operator backend fallback count. The comparison covers observable parser behavior and correct answers for the two sampled prompts. It makes no claim about token-for-token parity.

采样器在 FlashInfer 缺失时使用 vLLM 的 Torch API 实现，该进程中的 Torch API 由 Jittor 提供。Jittor 算子后端回退实测为零。对照只覆盖两条采样请求的解析行为和答案正确性。

[Reviewed receipt and raw artifact SHA-256 digests / 验收回执与原始产物摘要](qwen3-reasoning-parser-201834.json) · [Earlier run and reproduction history / 原有作业及复现记录](qwen3-reasoning-parser-200537.md)

## Reproduction / 复现

1. Prepare Python 3.11 with the tested Swift/vLLM dependencies, an NVIDIA CUDA environment and the official Linux x86-64 vLLM 0.11.0 wheel. Check out the Jittor adapter commit above. The tested Swift tree is the pinned upstream revision with the documented [evaluation import patch](realworldqa-vllm-piecewise-200504/swift.patch) applied and committed. The runner verifies the tree hash, so the local commit metadata may differ.
2. Set absolute paths `JITTOR_COMPAT_SOURCE`, `SWIFT_SOURCE`, `VLLM_WHEEL`, `QWEN3_MODEL` and `RESULT_DIR`. `RESULT_DIR` must be a new evidence directory outside the checkout. Run [`run.sh`](../../tools/task_qwen3_reasoning_parser/run.sh) inside a one-GPU allocation. It verifies the model manifest and original script, stages the versioned adapter from the wheel, uses the verified FX graph, and records the startup audits and inference output. Provide the tested dependency roots through the environment if they are installed outside the active Python environment.
3. In a separate environment with native PyTorch 2.8.0 and vLLM 0.11.0, stage the same model under `Qwen/Qwen3-8B` relative to the working directory. Disable the shim, select one GPU, and set `VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0`. Run [`native.py`](../../tools/task_qwen3_reasoning_parser/native.py) with the pinned official script path. Pass both output logs to [`compare.py`](../../tools/task_qwen3_reasoning_parser/compare.py).
4. The recipe enables thinking and sets the context to 16,384 tokens, the batch limit to 2,048 tokens and the sequence limit to four. It preserves the official model, prompts, temperature 0.7 and 8,192-token request limit.

中文复现步骤。先准备 Python 3.11、单卡 CUDA、官方 vLLM wheel、表中指定的 Jittor 提交及应用 eval 导入补丁后的 Swift 源码。填入上述五个绝对路径，在单卡分配内运行 `run.sh`。模型和原例程均作哈希检查，原始日志写入仓外。原生对照在独立环境运行 `native.py`，然后用 `compare.py` 核验两份日志。该配方的 thinking 与容量限制是明确的单卡配置，仓库默认安装及其他模型、版本和设备不在本次验收范围内。

## Delivered entry verification / 交付入口复测

The published runner from downstream commit `4681c7e1aceac85e404b48b156d96872545792f7` ran unchanged on one RTX 4090. Slurm step `201895.0` completed in 22 minutes 8 seconds with exit code 0. Both output channels and answers passed against the preserved native reference `201791.0`. This run recorded 2,874 decoder forwards, 8,598 CUDA Graph replays, zero Jittor backend fallbacks and five passing process audits.

新仓交付提交中的 `run.sh` 原样在一张 RTX 4090 上完成端到端复测。作业 `201895.0` 耗时 22 分 8 秒，退出码为 0。两条请求的返回通道和答案均通过复用的原生对照 `201791.0`。实测 2,874 次解码前向、8,598 次 CUDA Graph 重放、Jittor 算子后端回退 0，5 个进程审计均通过。

[End-to-end receipt and 19 original artifact hashes / 端到端回执与 19 份原始产物哈希](qwen3-reasoning-parser-201895.json).
