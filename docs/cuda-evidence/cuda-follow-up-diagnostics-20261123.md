# CUDA follow-up diagnostics / CUDA 后续诊断

These records cover selected attempts observed on 2026-11-23. A Slurm allocation or successful process exit alone does not establish feature acceptance. No new passing configuration is claimed here.

以下为 2026-11-23 核对的选定尝试。Slurm 资源分配或进程正常退出不能单独证明功能验收，本页不新增通过配置。

<a id="agent-training"></a>

## Agent fine-tuning / Agent 微调

- Scope / 范围: `examples/train/agent`, original DeepSeek-R1 task, R2 follow-up.
- Jobs `199520`, `199522`, and `199528` each had one GPU allocated and ended with `FAILED 88:0`. The `199522.0` accounting record ended `FAILED 6:0` and did not list a GPU in its own allocation. These allocations do not establish that the official training step ran.
- 三个作业各获配一张 GPU，均以 `FAILED 88:0` 结束。`199522.0` 以 `FAILED 6:0` 结束，步骤自身的资源记录未列 GPU。本批无官方训练通过证据。复测前需核清启动失败原因。

- Follow-up / 后续：[bounded Hermes LoRA training / Hermes LoRA 限定训练](agent-hermes-lora-cuda.md). [ReAct GPU memory diagnostics / ReAct 显存诊断](agent-react-cuda-diagnostic.md).

<a id="sglang-inference"></a>

## SGLang inference / SGLang 推理

- Scope / 范围: `examples/infer/sglang/demo.sh`, frozen v6 with a prebuilt kernel.
- CUDA step `199525.0` was allocated one GPU and ended `FAILED 86:0`. An earlier v4 receipt records a cuSPARSE error. The v6 log reports a missing prebuilt kernel at a previous job’s node-local path.
- v6 单卡步骤实际分配了 GPU，最终退出码为 `86:0`。v4 回执留有 cuSPARSE 首错，v6 日志显示前一作业的节点本地目录缺少预编译 kernel。

- Follow-up / 后续：[v8 single-GPU functional pass / 单卡功能通过](sglang-official-demo-v8.md).

<a id="phi4-plugins"></a>

## Phi-4 training plugin / Phi-4 训练插件

- Scope / 范围: `examples/train/plugins/tuner_phi4_mm.sh`, boundary diagnostic r2.
- Step `199523.0`: one GPU, `FAILED 1:0`. The native PyTorch reference was recorded. The Jittor phase did not execute, so the first divergent Jittor gradient boundary is still unresolved.
- 单卡作业保留了原生 PyTorch 参考结果，Jittor 阶段没有执行。此结果不能用于判定插件的 CUDA 梯度或训练通过。
- Raw stdout SHA-256 / 原 stdout 哈希: `687f2230c7362bafc8a596b3d4da6fab964f4738f5df2e348a242f4e5dc1a0a9`
- Raw stderr SHA-256 / 原 stderr 哈希: `198b65a031b7dc65879d966628210201a170445872ef3fe4a8c164de9f1952e9`

<a id="multimodal-inference"></a>

## Multimodal inference / 多模态推理

- Scope / 范围: `examples/infer/demo_mllm.py`, original model and audio input.
- Step `199019.0` (r9) used one GPU and ended `FAILED 1:0` after a native crash on the first audio sample. The expected shape trace was absent, so the relationship to the earlier LayerNorm mismatch is unconfirmed.
- r9 在首条音频样本触发原生崩溃，未留下预期的形状记录。不能确认与早期 LayerNorm 末维不符同源。
- The r10 follow-up, `199975.0`, was observed with one GPU; no accepted result was available at review. / r10 单卡步骤已启动，审查时没有可登记的验收结果。

<a id="vlm-evaluation"></a>

## Vision-language evaluation / 视觉语言模型评估

- Scope / 范围: `examples/eval/vlm`, original workflow and eager diagnostics. The original `198881.0` ended `FAILED 124:0`; `199747.0` ended `FAILED 1:0`. The runs below are diagnostics and provide no accepted official evaluation result. / 原例两轮失败，下表为定位用试验，尚未通过官方评估。

| Job / 作业 | First error / 首错 | Terminal receipt SHA-256 / 终态回执哈希 |
| --- | --- | --- |
| 199894 | Video batch resize passed a rank greater than four to Jittor interpolation / 视频批次插值输入超过四维 | `862ab755b88d819a8d90c25e3a879511b32fe0c9bd0030756c15344da858fc3f` |
| 199904 | String repetition reached native Tensor multiplication / 字符串重复进入原生 Tensor 乘法 | `76051dcf21aaed7a292f1e9416229a3483a04f1cbede61e72bd5cde1bfb83db4` |
| 199917 | Synthetic video profile OOM: 2,058 MiB requested, 395 MiB free / 合成视频预检显存不足 | `cb3cee258223c5cc7d45e46265f848c1c19798d90feb7369055176e5eb6ece9a` |
| 199935 | Scalar conversion led to a cross-backend comparison / 标量转换后跨后端比较失败 | `865a61d90f0aa5afd01244a10be0d33725f25b26c9a34bd664ec4ebf2d7e2634` |
| 199952 | Rotary-position concatenation encountered a placement mismatch; step later cancelled / 旋转位置编码拼接放置不一致，随后取消 | `b1b25858ed91d359627bb6e515770ed4b9685f05278fceea2b8d5a089726f062` |
| 199966 | Scalar division in the rotary cache created an operand on a different device; step later cancelled / 旋转缓存除法构建了不同设备上的操作数，随后取消 | `4a253d2f85771bdcad99c90cadb178215075810ad9403c251149e9ffec9eb02e` |

<a id="self-cognition"></a>

## Self-cognition fine-tuning / 自我认知微调

- Scope / 范围: `examples/notebook/qwen2_5-self-cognition`.
- Step `198866.0` used one GPU and returned `COMPLETED 0:0` after 94 steps. The logged gradient norms were zero and LoRA weight hashes at checkpoints 50 and 94 matched. The optimizer diagnostic reported a variable outside its managed parameter set. This checkpoint does not establish successful training.
- `198866.0` 单卡跑到 94 步，梯度范数为零，第 50、94 步 LoRA 权重哈希相同。最早核实的优化器诊断提示变量不在其管理范围。训练更新未验收。
- Allocation `199743` timed out without a numeric training step. A separate one-GPU gradient diagnostic, `199976.0`, was observed but had no accepted result at review. / `199743` 资源申请超时，未产生数字训练 Step。`199976.0` 单卡梯度诊断已启动，审查时没有可登记的验收结果。

## Accounting and evidence / 作业记录与证据

On a host with access to the original Slurm accounting, query a listed Job ID or Step ID with `sacct -j <id> --format=JobID,State,ExitCode,AllocTRES,JobName`. The hashes above identify the retained terminal receipts or named raw streams. Raw output and local runner material remain outside the public repository.

可在能够访问原 Slurm 计费记录的主机上按上面的命令核对作业号或 Step ID。哈希标识留存的终态回执或指定原始流。公开页保留可公开摘要，原始输出与本地 runner 材料保留在仓库之外。
