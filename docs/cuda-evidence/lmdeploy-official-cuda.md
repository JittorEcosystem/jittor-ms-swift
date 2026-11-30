# LMDeploy 官方脚本 CUDA 验收

上游 ms-swift 固定于 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`。两个脚本保留原模型、数据集、样本数、拓扑和生成参数，启动包装只添加结果文件路径。生成引擎为 LMDeploy TurboMind。Jittor 候选使用任务局部兼容层和 Jittor 2.0.2 CUDA 运行时，禁止后端回退。

## Batch DDP

`batch_ddp.sh` 使用 Qwen2.5-1.5B-Instruct、四张 RTX 4090、BF16 和原始中文 Alpaca 验证输入。LMDeploy 版本为 0.9.2.post1，原生环境使用 PyTorch 2.7.1+cu126。两次运行分别完成 1,000 条预测，四个进程各 250 条。逐条比对后，输入及顺序一致。官方生成使用采样，1,000 条中 31 条原始回答逐字一致。

固定四条原始输入的补充探针中，候选和独立原生 PyTorch CUDA 的提示 token 与首个生成 token 均 4/4 一致。原生和候选在同一 TurboMind 后端上返回的序列一致，最大绝对 logprob 差为 0。独立 PyTorch CUDA 与候选的首 token logprob 最大绝对差约 0.332。

## MLLM TP

`mllm_tp.sh` 使用 InternVL2.5-1B、两张 RTX 4090、FP16、TP=2、视觉批大小 8 和官方 CAPTCHA 前 1,000 个样本。LMDeploy 版本为 0.8.0，独立原生环境使用 PyTorch 2.6.0+cu126 在 CUDA 上运行视觉编码器，交给双卡 TurboMind 生成。4 张官方图像共 20 个图块的预处理输出与原生 Torchvision 逐元素一致，最大绝对差为 0。候选使用独立 Jittor CUDA 进程运行 FP16 视觉编码，将 CPU 特征数组交给原生 TurboMind 进程执行双卡生成。

两次均生成 1,000 条非空预测，图像和提示顺序一致。验证码标签在输出中独立出现（忽略大小写）的样本数，候选为 780/1,000，原生为 802/1,000。逐字相同的回答有 28 条。标签出现率用于辅助比较独立采样的回答。

## Slurm 运行记录

| 运行 | Step ID | 节点 | RTX 4090 卡数 | 退出码 |
|---|---|---|---:|---|
| 文本原生 | `216014.0` | cscg-qh04 | 4 | `0:0` |
| 文本候选 | `216085.0` | cscg-qh08 | 4 | `0:0` |
| 文本首 token 对照 | `216277.0` | cscg-qh04 | 1 | `0:0` |
| 图文原生 | `216257.0` | cscg-qh06 | 2 | `0:0` |
| 图文候选 | `216521.0` | cscg-qh06 | 2 | `0:0` |

## 复现

分别安装 LMDeploy 0.9.2.post1 和 0.8.0，为每个原生对照保留独立环境。从包含脚本所用原模型路径的目录启动，脚本校验和与数据集 ID 见[验收回执](lmdeploy-official-cuda.json)。回执记录了 Jittor CUDA 13 源码包的摘要。[相关运行时与编译配置](qwen3-vl-training-4090.md)

四卡配置在 LMDeploy 0.9.2.post1 的独立 `site-packages` 根目录应用 `text-site.patch`。补丁把动态符号解析限制在 TurboMind 扩展导入期间，并用 Jittor 的 DLPack 导入器读取扩展输出。从 Jittor PyTorch 兼容环境运行 `run-official.sh SWIFT_CHECKOUT batch_ddp RESULT_JSONL`，设置 `backend_fallback=error` 和 `async_execution=0`。

双卡配置在 LMDeploy 0.8.0 的独立 `site-packages` 根目录应用 `vision-site.patch`，在暂存的 InternVL2.5-1B 模型目录应用 `vision-model.patch`，两个补丁均使用 `-p1`。模型补丁在位置网格和输入图块尺寸相同时直接使用原学习权重。候选保留官方每次最多八张图的参数，视觉编码内部逐图块计算，按原顺序拼接。

从 CUDA 12.6 原生 LMDeploy 0.8.0 环境运行 `run-vision-bridge.sh SWIFT_CHECKOUT RESULT_JSONL`。通过 `LMDEPLOY_VISION_BRIDGE_PYTHON`、`LMDEPLOY_JITTOR_PYTHONPATH` 和 `LMDEPLOY_JITTOR_LIBRARIES` 指定隔离的 CUDA 13 Jittor 编码进程环境，模块路径须包含应用补丁后的 LMDeploy。两个原生对照使用各自的未修改环境运行 `run-official.sh`。对照脚本依次接收原生和候选 JSONL。

[任务启动器、补丁和对照脚本](../../tools/task_lmdeploy_cuda)

[上游官方 LMDeploy 示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)
