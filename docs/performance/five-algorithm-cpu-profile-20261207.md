# Swift 五类训练算法更新核心的 CPU 画像

[完整英文说明与安装、执行命令](five-algorithm-cpu-profile-20261207.en.md)

本次选择 SFT/LoRA、DPO、GRPO、PPO、GKD，分别覆盖适配器监督微调、偏好对训练、组相对策略优化、策略与价值联合优化、教师学生蒸馏。测量范围是固定 batch 的更新核心，包含清梯度、前向、原算法损失、反向与 SGD 更新。分词、数据加载、生成、奖励计算、分布式通信、检查点保存和模型初始化不在计时范围内；GRPO/PPO 使用固定 rollout batch。这些结果不作为完整 trainer、原 support 流程或官方单测通过证据。

Jittor 使用公开 `Jittor/jittor` 的 `2.0-refactor` 分支提交 `80beaa11efbf0db80d17a45ba8fcb04a8d59fc2f`，没有叠加本地私有 Core 补丁，调用该分支的 `jt.profile`。算法源码固定到公开 `modelscope/ms-swift` 的 `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`；相关损失文件与所执行 AST 的哈希均保存在结果中。Native PyTorch 物理分发为 2.10.0+cpu；Jittor 一臂由同一 Core 的 jittor-compat 提供 Torch namespace，对外 API 版本与物理分发版本分别记录。共有依赖版本已独立核对一致，完整包清单随原始结果提供。

两臂都采用随机初始化的 tiny Qwen2，非预训练权重：词表 512、隐藏维度 64、中间维度 128、2 层、4 个注意力头、2 个 KV 头，eager attention，FP32，无 dropout、无 KV cache。batch 为 4×32，前 16 个 token 为四条样本共有的合成 prompt，后 16 个为 completion。所有参数均以显式 NumPy seed 生成的相同数组覆盖，RMSNorm 权重为 1，LoRA B 为 0；输入和初始参数的 SHA256 逐臂核对。

LoRA 作用于 q/v 投影，rank 8、alpha 16。DPO 使用两组 chosen/rejected 对、sigmoid loss、beta 0.1、无 label smoothing。GRPO 使用两个两样本组、固定正负优势、token 级 0.2 clipping、beta 0.04。PPO 保留固定旧策略 log-probability 与 value，策略/value clipping 均为 0.2，value 系数 0.1。GKD 使用全词表 JSD、beta 0.5、温度 1，教师前向包含在更新计时中。优化器统一为学习率 0.001、无 momentum 的 SGD，没有 scheduler 或梯度裁剪；这是一套共有的画像配置，不是各 trainer 的默认训练配置。

脚本执行完整原 Swift `DPOTrainer.dpo_loss` 与 `GRPOTrainer._compute_loss_and_metrics` 方法 AST，完整导入原 `gkd_loss.py` 模块；PPO 从 TRL 0.26.2 原训练循环提取 `vpredclipped` 到 `loss` 的完整语句，保留损失与掩码计算。SFT 使用原 Transformers/PEFT 前向及 causal-LM loss。轻量对象提供固定 batch 与单进程指标接口，不调用完整 trainer 构造器。

测量机器为双路 Intel Xeon Gold 6348，Linux x86_64、Python 3.11.3、GCC 11.4。每个进程固定在逻辑 CPU 8–11，实际 intra-op 线程均为 4。两臂都调用 `set_num_interop_threads(1)`：原生 PyTorch 将 inter-op 池设为 1；固定公开 Jittor 的兼容 setter 明确标为未实现的 no-op，其近似 getter 返回主机 CPU 数（本机为 112），不能视为执行线程池大小。因此本次不声明 inter-op 池配置相等。每个算法与 backend 使用独立新进程，按相同初始参数连续执行 5 步预热、5 步无 profiler 计时、1 步 profile。首轮 2 步预热、3 步计时存在明显瞬态下降，已保留为仓外试跑，未混入最终比较。

Jittor 使用 `jt.profile(device=False, memory=True, python=True, shapes=True, sync=True, nvml=False)`；Native 使用 CPU activities、shapes、memory 的 `torch.profiler.profile`。每臂保存完整算子表、结果 JSON 与 Chrome trace，trace 以 gzip 无损压缩，`MANIFEST.json` 保存文件 SHA256。CPU 画像没有加速器设备时间。Jittor 的融合算子与 ATen 事件并非一一对应，算子 host 时间也不等于整个区域墙钟时间。

跨 backend 的耗时比只使用五个无 profiler、已同步样本的中位数。两种 profiler 的插桩不同，其区域时长只用于各自归因；分配统计也不能直接当作可比进程 RSS。五个小模型样本只说明本配置，不代表生产吞吐或硬件总体排名。PPO 的最终画像确实记录到约 56.918 ms 的编译/查找区间，该事实保留在原 trace 和报告中，未计入无 profiler 耗时比。

每项成功结果均检查损失有限、梯度非零且有限、CPU 与 backend 身份正确。Jittor 还检查 namespace 属于实际 Jittor 后端、零 fallback、零 native Torch 数值库映射；Root 独立复核了权重/输入哈希、模型配置、线程/亲和性、可训练参数量、原损失源码及两臂损失轨迹。安装使用独立环境和完整普通依赖解析，未修改既有验收 prefix。复现时请按英文说明建立两个环境，使用公开源码 pin、`constraints-common.txt` 与显式 `--warmup 5 --steps 5` 参数；另一机器应选择实际可用的四个 CPU 并记录，不能将不同机器的绝对毫秒数直接作同机比较。

## 实测结果

# Five algorithm CPU update-core profile results

| Algorithm | PyTorch unprofiled median ms | Jittor unprofiled median ms | Jittor / PyTorch | Max abs loss difference |
| --- | ---: | ---: | ---: | ---: |
| lora | 5.024 | 11.206 | 2.23x | 4.77e-07 |
| dpo | 7.591 | 16.627 | 2.19x | 7.75e-07 |
| grpo | 6.053 | 14.158 | 2.34x | 1.04e-07 |
| ppo | 10.971 | 24.901 | 2.27x | 9.87e-08 |
| gkd | 8.253 | 17.617 | 2.13x | 2.33e-09 |

Five warmup updates, five unprofiled synchronized timings, one profiled update. FP32, tiny Qwen2, batch 4x32, four CPU threads. These are fixed-batch update cores, not end-to-end trainers.

| Algorithm | Jittor profile wall ms | Python/graph ms | Planning ms | Compile/lookup ms | Operator launch ms | Operators |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| lora | 13.038 | 6.446 | 0.624 | 0.0016 | 5.966 | 526 |
| dpo | 18.992 | 7.916 | 1.246 | 0.0041 | 9.826 | 849 |
| grpo | 16.413 | 7.845 | 0.965 | 0.0045 | 7.598 | 601 |
| ppo | 86.777 | 14.272 | 1.653 | 56.9178 | 13.934 | 1076 |
| gkd | 19.985 | 8.090 | 1.110 | 0.0047 | 10.780 | 880 |

Each backend has its own full operator table, raw result and gzip-compressed Chrome trace. `pair-review.json` records hashes, loss differences, aggregate-gradient checks and all timing samples. Full profile wall times use different instrumentation; use unprofiled timing for ratios.

原始画像及环境证据：https://gist.github.com/changgaoqin/410d051aa001a6b1fdfd9ebb5b874fba
