# CUDA LoRA 新进程恢复代表验收

CUDA-05 专用；不声明固定 FULL SFT 协议、整个 LoRA 目录或其他配置已通过。

基于 `tools/training/swift_training_probe.py` 的 tiny Llama checkpoint/tokenizer
构造器、`_ecosystem_runner._import_torch`、`protocol_runtime.framework_identity`
及 `upstream_inventory.verify_installed`，保持真实 VCS/RECORD 与源码守卫。
参考官方 `upstream/snapshot/tests/train/test_resume_from_checkpoint.py`，调用公开
`SwiftSft`、`SftArguments.resume_from_checkpoint` 与所注册的 `Seq2SeqTrainer`。
观察回调不替换训练、优化器、保存或恢复实现。

冻结配置：Llama hidden=32、intermediate=64、1 层、4 attention heads、2 KV heads、
vocab=64；FP32；q_proj/v_proj LoRA rank=4、alpha=8、dropout=0；四个可训练 A/B
参数；AdamW lr=0.001、weight_decay=0；linear scheduler、无 warmup、无裁剪；
batch=1、三次更新、seed/data_seed=0；六条固定输入，关闭 shuffle；每步公开保存。
LoRA 初始权重通过同一份显式 fixture 固定，B=0，首步 A 梯度为零允许。
初始 checkpoint 构造仅在 CUDA 计算节点内执行，不作为 CPU 后端验收。

每个后端分别启动三个独立 Python 进程：continuous 执行三步；split 保持
max_steps=3，但回调在第二步要求停止并保存；resume 从 checkpoint-2 继续第三步。
不能将 split 的 max_steps 改成 2，否则会改变调度器轨迹。
记录每步全部参数、全部参数梯度（含 None/零掩码）、logits/loss、完整优化器/
调度器状态、Python/NumPy/CPU/CUDA RNG、实际输入，用输入序列核验数据游标。
恢复进程在公开 on_train_begin 回调内主动扰动四类 RNG，再由 Trainer 在恢复
首个 forward 前加载 checkpoint RNG，避免无 dropout 时仅种子相同造成假通过。
逐后端连续/恢复要求精确相等；跨独立原生 Torch 与 Jittor 的浮点比较预设
atol=3e-4、rtol=3e-3，整数输入和零梯度掩码精确；跨实现 RNG 编码不比较。
比较器只容许两种已知序列化差异：Torch AdamW 的固定 `decoupled_weight_decay=true`
字段（Jittor AdamW 由类本身实现，省略该字段），以及双方值为 false 的默认
Transformer scheduler 字段（另一端省略）；所有实际参数组和scheduler数值状态仍逐项比较。
检查所有冻结参数不变、四个 adapter 参数最终更新、六项 checkpoint 文件存在。

在 Slurm CUDA 节点设置独立环境、缓存和外部 `STATE` 后运行：

```bash
python resume_probe.py prepare --backend torch --state "$STATE"
# 每次调用均为全新进程。先 torch，后 jittor；只使用对应独立环境的 python。
python resume_probe.py continuous --backend torch --state "$STATE"
python resume_probe.py split --backend torch --state "$STATE"
python resume_probe.py resume --backend torch --state "$STATE"
# 对 jittor 重复 continuous/split/resume。
python compare_resume.py "$STATE"
```

`measurement.json/.npz` 保存完整观测；`comparison.json` 是验收结果。
运行失败只能报告实际到达的阶段，不能因为脚本存在就标为支持。
