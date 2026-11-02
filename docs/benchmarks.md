# 真实训练步测速

[English](benchmarks.en.md) · [README](../README.md)

提供 `full-sft` 与 `lora-sft`：调用原始 `SwiftSft` / Trainer，由 Trainer 执行 loss、backward 和 SGD 更新。后者是官方训练策略的 LoRA，不能当成 Swift-native tuner 全集验收。默认 tiny Llama、FP32、单进程；只用于工具烟测，不是生产性能成绩。

```bash
# Native Torch environment only: create offline shared inputs.
python tools/prepare_tiny.py --output "$STATE/input"
python tools/benchmark.py --backend torch --device cpu --task full-sft --model "$STATE/input/model" --dataset "$STATE/input/train.jsonl" --warmup 1 --iterations 3 --write-initial-state "$STATE/initial.npz" --output "$STATE/torch.json"
# Candidate environment: load every oracle parameter/buffer, including backbone.
python tools/benchmark.py --backend jittor --device cpu --task full-sft --model "$STATE/input/model" --dataset "$STATE/input/train.jsonl" --warmup 1 --iterations 3 --initial-state "$STATE/initial.npz" --output "$STATE/jittor.json"
python tools/compare_benchmarks.py --oracle "$STATE/torch.json" --candidate "$STATE/jittor.json"
```

切换 `lora-sft` 时用新的初态与输出文件。`--batch`、`--max-length`、`--seed`、warmup 和迭代数须两侧一致。输入 checkpoint/数据文件、全部 named_parameters+named_buffers（包括冻结骨干）均绑定哈希；不能只传 LoRA state_dict。两个解释器分别安装相同 Swift 配方。

每个真实 optimizer step 起止都同步设备；warmup 不计入中位数。记录执行步数、更新参数、原始逐轮时间、每秒输入样本、硬件/版本/完整源码身份。初始化、数据编码、日志及保存不全部包含在 step 时延内，不能据此宣称端到端吞吐。只有实际非零参数更新才写成功报告。

比较工具拒绝输入、参数、shape 配置、芯片或源码不同的结果。它只比时间，不核验全部梯度/多步数值轨迹；支持升级需按[验收规则](testing.md)另做数值对拍。新仓没有 Jittor 真机测速成绩。

完整梯度和三步训练数值验收使用[固定训练协议](testing.md)，测速结果不替代它。
