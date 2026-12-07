# Five Swift algorithm update cores: matched CPU profiles

[中文](five-algorithm-cpu-profile-20261207.md) · [Reproduction script](../../tools/profiling/five_algorithm_profile.py) · [Dependency constraints](../../tools/profiling/constraints-common.txt)

This benchmark profiles SFT/LoRA, DPO, GRPO, PPO and GKD. These cover adapter-based supervised fine-tuning, pairwise preference training, group-relative policy optimization, policy/value optimization and teacher/student distillation in the current Swift integration.

The measured scope is a **fixed-batch update core**, including zero-grad, model forward, the original algorithm loss, backward and an SGD update. It is not an end-to-end trainer benchmark. Tokenization, data loading, generation, reward evaluation, distributed communication, checkpoint saving and model initialization are outside the timed region. In particular, GRPO/PPO consume a fixed rollout batch; these profiles do not measure rollout throughput or qualify the original support workflows.

## Pinned sources and workload

- Jittor: public `Jittor/jittor`, branch `2.0-refactor`, commit `80beaa11efbf0db80d17a45ba8fcb04a8d59fc2f`. The Jittor arm has no private Core patch overlay. The tool is the branch's `jt.profile`, not `profile_scope`.
- Original Swift algorithm source: public `modelscope/ms-swift`, commit `ff5128777dd3dc5538f1a95fbcc29442c327d7d2`.
- Transformers 5.4.0, PEFT 0.18.1, TRL 0.26.2, NumPy 2.2.6. Native PyTorch distribution: 2.10.0+cpu. The Jittor Torch namespace is supplied by the same public Core's `jittor-compat` distribution; its API-advertised version is recorded separately from installed package metadata.
- Randomly initialized **tiny Qwen2**, not pretrained model weights: vocabulary 512, hidden size 64, intermediate size 128, 2 decoder layers, 4 attention heads, 2 KV heads; eager attention, FP32, no dropout, no KV cache.
- Batch `[4, 32]`: a shared 16-token synthetic prompt and 16-token completions. Weights and inputs come from explicit NumPy seeds and their SHA256 values are recorded. Both arms overwrite every model parameter with the same arrays. RMSNorm weights are one; LoRA B starts at zero.
- LoRA: q/v projections, rank 8, alpha 16. DPO: two chosen/rejected pairs, sigmoid loss, beta 0.1, no label smoothing. GRPO: two groups of two, fixed +/-1 advantages, token-level clipping 0.2, beta 0.04. PPO: fixed old log-probabilities/value predictions, policy and value clipping 0.2, value coefficient 0.1. GKD: full-vocabulary JSD, beta 0.5, temperature 1.0, local teacher forward included.
- SGD, learning rate 0.001, no momentum; no scheduler or gradient clipping. This is a shared profiling fixture, not each trainer's default optimizer configuration.
- 5 warmup steps, 5 separately measured steps without a profiler, then 1 profiled step. All eleven steps update parameters continuously from the same initial arrays in both arms. One fresh process per backend/algorithm. An earlier 2-warmup/3-measurement pilot showed transient timing decay and is preserved outside the final results.

The script compiles the complete original Swift `DPOTrainer.dpo_loss` and `GRPOTrainer._compute_loss_and_metrics` method ASTs without rewriting their bodies, imports the original complete `gkd_loss.py` module, and extracts the whole original TRL PPO loss statements from `vpredclipped` through `loss`. The Qwen2/PEFT forward and supervised causal-LM loss stay in Transformers/PEFT. Symbol ranges, original file SHA256 and AST hashes are saved. Lightweight objects supply the fixed batch and single-process metric collection; full trainer constructors are not invoked.

## Reproduction

Use Linux x86_64, Python 3.11 and GCC 11. The measured machine was a dual-socket Intel Xeon Gold 6348 host. Each worker was pinned to logical CPUs 8–11 with 4 actual intra-op threads. Both call `set_num_interop_threads(1)`: native PyTorch sets its inter-op pool to 1; the pinned public Jittor compatibility setter is a declared unimplemented no-op, and its approximate getter returns host CPU count (112 here), not an observed execution-pool size. Inter-op pool equivalence was not established. Choose four available CPUs on another host and report that choice; do not compare absolute milliseconds across different CPUs as if they were the same machine.

Copy the linked script and constraints into a separate working directory before running the commands below. Create two separate virtual environments. Use ordinary pip resolution; do not install into an existing acceptance environment. `constraints-common.txt` preserves the recorded native package versions for dependency matching. The full measured package inventories accompany the result JSON files.

```bash
python3.11 -m venv native
python3.11 -m venv candidate
native/bin/python -m pip install pip==26.3
candidate/bin/python -m pip install pip==26.3

native/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -c constraints-common.txt \
  'torch==2.10.0+cpu' 'transformers==5.4.0' 'peft==0.18.1' \
  'trl==0.26.2' 'numpy==2.2.6'

candidate/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  -c constraints-common.txt \
  'torch==2.10.0+cpu' 'transformers==5.4.0' 'peft==0.18.1' \
  'trl==0.26.2' 'numpy==2.2.6' \
  'jittor @ https://codeload.github.com/Jittor/jittor/tar.gz/80beaa11efbf0db80d17a45ba8fcb04a8d59fc2f' \
  'jittor-compat @ https://codeload.github.com/Jittor/jittor/tar.gz/80beaa11efbf0db80d17a45ba8fcb04a8d59fc2f#subdirectory=compat'

git init swift-source
git -C swift-source remote add origin https://github.com/modelscope/ms-swift.git
git -C swift-source fetch --depth 1 origin ff5128777dd3dc5538f1a95fbcc29442c327d7d2
git -C swift-source checkout --detach FETCH_HEAD

native/bin/python -m pip check
candidate/bin/python -m pip check
```

The measured Jittor environment used archives made with `git archive` from these public commits and full ordinary resolution. This avoids cloning the local maintenance repository's object alternates. The additional ms-swift package was also ordinarily installed there; the benchmark executes algorithm source from `--swift-source` and does not import the Swift package initializer. The original native environment has additional unrelated packages; common dependency versions were checked equal before execution.

```bash
export CUDA_VISIBLE_DEVICES='' ASCEND_RT_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PIP_NO_INDEX=1

# Native arm. Each command creates a new output directory.
for algorithm in lora dpo grpo ppo gkd; do
  taskset -c 8-11 native/bin/python -I -B five_algorithm_profile.py \
    --backend torch --algorithm "$algorithm" --swift-source "$PWD/swift-source" \
    --output "$PWD/results/torch-$algorithm" --warmup 5 --steps 5
done

# Jittor arm: keep its cache and shim runtime separate from all other work.
export JITTOR_HOME="$PWD/jit-public-80be"
export JITTOR_TORCH_INDEPENDENT=1 JITTOR_TORCH_SHIM=1 JITTOR_NO_BUILD=0
export JITTOR_TORCH_KEEP_HOME=1 JITTOR_TORCH_KEEP_TMPDIR=1
export JITTOR_SKIP_TORCH_EXT=1 JITTOR_TORCH_SKIP_EXT_BUILD=1
export JITTOR_TORCH_PROJECT_ROOT="$PWD/swift-source"
export JITTOR_TORCH_CACHE_ROOT="$PWD/shim-cache" JITTOR_TORCH_RUNTIME_ROOT="$PWD/shim-runtime"
export JT_BACKEND=cpu JT_BACKEND_FALLBACK=error
export JT_BUILD_CC_PATH=/usr/bin/x86_64-linux-gnu-g++-11 JT_BUILD_NVCC_PATH=''
export JT_BUILD_USE_CUTT=0 JT_BUILD_USE_MPI=0 JT_BUILD_USE_NCCL=0
export JT_CUDA_KERNEL_MATH=strict JT_USE_PARALLEL_OP_COMPILER=0 DISABLE_MULTIPROCESSING=1
for algorithm in lora dpo grpo ppo gkd; do
  taskset -c 8-11 candidate/bin/python -I -B five_algorithm_profile.py \
    --backend jittor --algorithm "$algorithm" --swift-source "$PWD/swift-source" \
    --output "$PWD/results/jittor-$algorithm" --warmup 5 --steps 5
done
```

For Jittor the script calls `jt.profile(device=False, memory=True, python=True, shapes=True, sync=True, nvml=False)` and exports its summary, host split, operator table and Chrome trace. Native uses `torch.profiler.profile` with CPU activities, shapes and memory enabled, and exports its table and Chrome trace. Jittor's CPU profile has no accelerator/device time. Its operator host time includes CPU operator execution; fused operators do not correspond one-to-one to ATen events.

Use the five **unprofiled**, synchronized timings for cross-backend wall-time comparisons. The profiler sessions use different instrumentation and their wall times are not a speed-ratio denominator. Five samples on a small model describe this fixture only; they are not production throughput or a robust hardware-wide ranking. Profile peak allocation categories also differ and should not be treated as directly comparable process RSS.

Each successful result asserts finite losses, a nonzero finite aggregate gradient, CPU execution and correct backend identity. The Jittor arm additionally asserts zero backend fallback and zero loaded native Torch numeric DSO mappings. Compare both arms' input hashes, initialization hashes, model configuration, affinity, trainable parameter count, original loss source hashes and loss trajectories before interpreting the profile. Preserved failed setup attempts are not profile results.

Raw logs, model/cache files, JSON results and Chrome traces remain outside this repository. The Core issue links the separate public evidence bundle; this repository contains the reproduction code, dependency fixture and derived report only. The captured PPO profile includes a 56.918 ms compile/kernel-lookup phase; the unprofiled timings remain separate and that observation is retained.

## Measured results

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

Raw profiles and environment: https://gist.github.com/changgaoqin/410d051aa001a6b1fdfd9ebb5b874fba
