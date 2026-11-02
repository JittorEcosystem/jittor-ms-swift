# Real training-step benchmarks

[中文](benchmarks.md) · [README](../README.en.md)

Tasks `full-sft` and `lora-sft` call original `SwiftSft` / Trainer; Trainer owns loss, backward and SGD updates. LoRA here is the official Trainer strategy, not acceptance of every Swift-native tuner. Defaults use tiny Llama, FP32 and one process for tooling smoke, not a production score.

```bash
# Native Torch environment only: create offline shared inputs.
python tools/prepare_tiny.py --output "$STATE/input"
python tools/benchmark.py --backend torch --device cpu --task full-sft --model "$STATE/input/model" --dataset "$STATE/input/train.jsonl" --warmup 1 --iterations 3 --write-initial-state "$STATE/initial.npz" --output "$STATE/torch.json"
# Candidate environment: load every oracle parameter/buffer, including backbone.
python tools/benchmark.py --backend jittor --device cpu --task full-sft --model "$STATE/input/model" --dataset "$STATE/input/train.jsonl" --warmup 1 --iterations 3 --initial-state "$STATE/initial.npz" --output "$STATE/jittor.json"
python tools/compare_benchmarks.py --oracle "$STATE/torch.json" --candidate "$STATE/jittor.json"
```

Use new initial-state and report files for `lora-sft`. Match batch, max length, seed, warmup and iterations. Bind checkpoint/data hashes and every named parameter/buffer, including frozen backbone; a LoRA-only state_dict is insufficient. Install the same Swift recipe independently in both interpreters.

Synchronize at each real optimizer-step boundary; exclude warmup from the median. Reports retain executed steps, changed parameters, raw timings, input examples/s and hardware/version/full-source identity. Initialization, data encoding, logging and saving are not fully included in step timing; it is not end-to-end throughput. A successful report requires nonzero parameter updates.

Comparison rejects mismatched inputs, parameters, shape settings, hardware and source. It compares time only, not complete gradient/update trajectories. Numerical acceptance follows the [testing rules](testing.en.md). No Jittor hardware timing score is claimed for this new repository.

Use the [fixed training protocol](testing.en.md) for complete gradients and three-step numerical acceptance; timings do not replace it.
