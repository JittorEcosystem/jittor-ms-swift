# CUDA bounded results — 2026-11-09

[中文](cuda-results-20261109.md) · [English](cuda-results-20261109.en.md)

26 retained passing result records are reconciled here. They are not 26 additional completed tasks. Full support, code publication and numerical quality are separate claims. The 41/151 baseline is not recomputed in this reconciliation.

Original JUnit/strict assertions and recorded runtime identities are reviewed per receipt; missing identity/fallback evidence stays pending. Raw logs, weights and arrays remain in the external archive. All earlier failures remain retained.

| Result | Step | Review |
|---|---|---|
| [CUDA-12-OPSD-HTTP](../support/evidence/cuda-server-20261109/01-161535-225.json) | `161535.225` | Passing execution retained; audit/scope qualifications apply |
| [T04-FSDP2-LORA](../support/evidence/cuda-server-20261109/02-161087-392.json) | `161087.392` | Passing execution retained; audit/scope qualifications apply |
| [T04-LongLoRA](../support/evidence/cuda-server-20261109/03-161535-227.json) | `161535.227` | Passing execution retained; audit/scope qualifications apply |
| [T04-Custom-Dataset-NaN](../support/evidence/cuda-server-20261109/04-161535-233.json) | `161535.233` | Passing execution retained; audit/scope qualifications apply |
| [AGENT-HTTP-DEPLOY](../support/evidence/cuda-server-20261109/05-161535-236.json) | `161535.236` | Bounded run + recorded identity reviewed |
| [DDP-DEVICE-MAP](../support/evidence/cuda-server-20261109/06-161183-176.json) | `161183.176` | Bounded run + recorded identity reviewed |
| [AGENT-OPENAI-SDK-CLIENT](../support/evidence/cuda-server-20261109/07-161535-241.json) | `161535.241` | Bounded run + recorded identity reviewed |
| [AGENT-SWIFT-INFER-CLIENT](../support/evidence/cuda-server-20261109/08-161535-244.json) | `161535.244` | Bounded run + recorded identity reviewed |
| [T04-LOSS-SCALE-ALL](../support/evidence/cuda-server-20261109/09-161535-247.json) | `161535.247` | Passing execution retained; audit/scope qualifications apply |
| [AGENT-OPENAI-TEXT-COMPLETION](../support/evidence/cuda-server-20261109/10-161535-249.json) | `161535.249` | Bounded run + recorded identity reviewed |
| [T04-FSDP2-TWO-ROW-WORLD4](../support/evidence/cuda-server-20261109/11-161183-182.json) | `161183.182` | Passing execution retained; audit/scope qualifications apply |
| [T04-REFT](../support/evidence/cuda-server-20261109/12-161087-403.json) | `161087.403` | Passing execution retained; audit/scope qualifications apply |
| [NATIVE-NCCL-WORLD4](../support/evidence/cuda-server-20261109/13-161183-185.json) | `161183.185` | Passing execution retained; audit/scope qualifications apply |
| [T04-LISA-public-CUDA](../support/evidence/cuda-server-20261109/14-161087-404.json) | `161087.404` | Passing execution retained; audit/scope qualifications apply |
| [SWIFT-INFER-CLI-QWEN25](../support/evidence/cuda-server-20261109/15-161535-257.json) | `161535.257` | Bounded run + recorded identity reviewed |
| [T04-FSDP2-PUBLIC-SFT-RESUME-CONSTANT](../support/evidence/cuda-server-20261109/16-161087-406.json) | `161087.406` | Passing execution retained; audit/scope qualifications apply |
| [DEPLOY-MULTILORA-QWEN](../support/evidence/cuda-server-20261109/17-161535-279.json) | `161535.279` | Bounded run + recorded identity reviewed |
| [Swift InferClient base stream/InferStats](../support/evidence/cuda-server-20261109/18-161535-284.json) | `161535.284` | Bounded run + recorded identity reviewed |
| [Pure sigmoid DPO public Swift RLHF one-step CUDA](../support/evidence/cuda-server-20261109/19-161087-409.json) | `161087.409` | Bounded run + recorded identity reviewed |
| [Public OpenAI SDK tool-result roundtrip on Swift Transformers CUDA](../support/evidence/cuda-server-20261109/20-161535-290.json) | `161535.290` | Bounded run + recorded identity reviewed |
| [Public Swift InferClient infer_async nonstream two-request CUDA](../support/evidence/cuda-server-20261109/21-161535-292.json) | `161535.292` | Bounded run + recorded identity reviewed |
| [T04 public Swift KTO FP32 one-step](../support/evidence/cuda-server-20261109/22-161087-412.json) | `161087.412` | Passing execution retained; audit/scope qualifications apply |
| [T04 public Swift CPO FP32 one-step](../support/evidence/cuda-server-20261109/23-161087-414.json) | `161087.414` | Passing execution retained; audit/scope qualifications apply |
| [T04 public Swift SimPO FP32 one-step](../support/evidence/cuda-server-20261109/24-161087-415.json) | `161087.415` | Passing execution retained; audit/scope qualifications apply |
| [BOFT public Trainer numerical parity and C++ device guard](../support/evidence/cuda-server-20261109/25-boft-161535-155.json) | `161535.155 / .174 / .184` | Bounded run + recorded identity reviewed |
| [Public Swift GKD/OPSD three-seed training and checkpoint restore](../support/evidence/cuda-server-20261109/26-opsd-training-161535-202.json) | `161535.202` | Bounded run + recorded identity reviewed |

## Scope limitations

### CUDA-12-OPSD-HTTP

local Qwen2.5-1.5B + existing OPSD seed0 checkpoint3, Swift Transformers backend, health/models/nonstream/SSE/usage

- No vLLM/SGLang
- No semantic answer quality
- No new OPSD training

### T04-FSDP2-LORA

four-row fixture repeats original two rows to satisfy one sample/rank; Qwen2-0.5B BF16 LoRA one-step smoke

- Does not prove two-row sampler support at world4
- Binary/compat loaded file hash and fallback telemetry not yet independently in receipt; formal count awaits bounded audit

### T04-LongLoRA

TinyLlama one real training step, fp16 explicitly false; 22 grouped LongLoRA training attention calls q_len1024/group256/4 groups; 154/154 finite nonzero LoRA B gradients and updated checkpoint tensors

- FP16 AMP path remains failed and not accepted
- No wider model/length/config inference

### T04-Custom-Dataset-NaN

Qwen2-0.5B local custom STSB fixture, explicitly fp16=false; NumPy CPU logits/loss reference and CUDA first-fault hooks

- FP16-on path remains failed and is not accepted
- First observed nonfinite gradient is not proof of the internal kernel that first produced the invalid value
- No default precision behavior change or generic custom dataset claim

### AGENT-HTTP-DEPLOY

existing local Qwen2.5-1.5B, Swift 4.5.2 TransformersEngine/Jittor CUDA; real health/models/nonstream/SSE [DONE]/usage/forced function tool name and arguments; fallback delta 0

- Original Qwen2.5-7B Agent/vLLM path remains unavailable and untested
- No tool execution or semantic answer quality claim
- No vLLM/SGLang backend coverage

### DDP-DEVICE-MAP

local Qwen2-0.5B BF16 LoRA, two NCCL ranks across four RTX 4090, device maps rank0 0/2 rank1 1/3, two optimizer steps and checkpoint2; each rank two finite nonzero gradients and changed parameters, per-step hashes match, fallback0

- Does not cover distinct Qwen2.5-3B FP16 32K DP2xUlysses2 CE256 scenario
- No code push or main publication claimed

### AGENT-OPENAI-SDK-CLIENT

OpenAI SDK 3.42.1 real models.list, decoded nonstream completion and usage, follow-up conversation, 22 streamed chunks with content/finish and each chunk usage coherent; local Qwen2.5-1.5B Swift TransformersEngine/Jittor CUDA, 338/338 parameters cuda:0, fallback delta 0

- Original Agent Qwen2.5-7B/vLLM unavailable and untested
- No tool execution quality claim
- No network deployment/auth coverage

### AGENT-SWIFT-INFER-CLIENT

Native Swift InferClient.models and InferClient.infer one-item InferRequest/RequestConfig through aiohttp/dacite to ChatCompletionResponse dataclass; local Qwen2.5-1.5B-Instruct TransformersEngine/Jittor CUDA, 338/338 cuda:0 tensors, fallback0, coherent usage 14/63/77

- Original Agent Qwen2.5-7B/vLLM unavailable and untested
- No streaming or tool execution coverage in this native client case
- No semantic answer quality claim

### T04-LOSS-SCALE-ALL

existing local TinyLlama one real CUDA LoRA step, loss_scale=all plugin trace20, 154/154 finite nonzero gradients and optimizer updates, checkpoint1 with finite nonzero LoRA B; fp16=false, float32/eager

- Only one-step local TinyLlama/LoRA loss_scale=all configuration
- No FP16 AMP path claim
- Prior .243 pytest pass with Slurm FAILED 1:0 remains preserved and not counted

### AGENT-OPENAI-TEXT-COMPLETION

Public OpenAI SDK prompt/text completions.create via /v1/completions, actual text_completion object and nonempty text, coherent usage14/63/77; existing local Qwen2.5-1.5B-Instruct TransformersEngine/Jittor CUDA, 338/338 parameters cuda:0, fallback0

- Original Agent Qwen2.5-7B/vLLM remains unavailable and untested
- No chat/stream/tool execution or answer semantic quality claim in this node
- No model download

### T04-FSDP2-TWO-ROW-WORLD4

original two-row fixture, four actual FSDP2 ranks one step, sampler IDs 0/1/0/1, each rank 290 base DTensor shards and 336/336 finite nonzero trainable gradients and parameter updates, checkpoint1; Qwen2-0.5B BF16 LoRA

- One 0.5B BF16 LoRA step; not every N/world/shuffle/drop_last sampler combination
- No larger model/length/precision inference
- Prior .181 strict audit glob failure preserved; no DDP substitution

### T04-REFT

existing local Qwen2-0.5B one-step public Swift ReFT SFT, LoreftIntervention module1, three trainable parameters all finite gradients on cuda:0 and all finite nonzero optimizer deltas, 7169 nonzero gradient elements, checkpoint1 official key-derived artifact 29221 bytes

- No original remote Qwen2.5-7B plus self-cognition#1000 run
- No multi-layer/multi-step ReFT or inference/reload/merge quality claim
- Prior .401/.402 checkpoint assertion failures preserved

### NATIVE-NCCL-WORLD4

native Jittor CUDA/NCCL world_size=4, no Torch shim, five mixed collective types, 75 exact NumPy output checks per rank, fallback counter unchanged under backend_fallback=error

- Four-rank native collective topology only; not a new DDP/FSDP2 training pass
- Historical two-rank test is not recounted
- No guarantee of other collectives or node/GPU types

### T04-LISA-public-CUDA

adapted local Qwen2-0.5B one-step official Swift full-tuner LISA SFT on CUDA; active layers 2/3 each 12 parameter updates with finite nonzero gradients; 264 inactive parameters unchanged; fallback0; checkpoint CUDA reload 290 parameter hashes match final

- Original remote 7B/self-cognition recipe unavailable and untested
- Historical exact Torch/Jittor layer parity 71/74 boundaries differs and remains unresolved
- Only one step, float32, adapted local dataset

### SWIFT-INFER-CLI-QWEN25

true public console swift infer one-prompt stream, local Qwen2.5-1.5B, TransformersEngine/Jittor CUDA; official list-form child dispatch and infer_main scope traced, 338/338 parameters cuda:0, fallback0, nonempty Ready. stream and matching JSONL

- No vLLM/SGLang
- No original Agent 7B path
- No semantic answer-quality claim

### T04-FSDP2-PUBLIC-SFT-RESUME-CONSTANT

public Swift four-rank FSDP2 LoRA SFT fresh-process checkpoint restore using local Qwen2-0.5B/two-row fixture: optimizer step1->2, scheduler epoch1->2, trainer global step1->2, per-rank 336 finite nonzero trainable updates, fallback0, changed adapter hash

- Original one-step cosine scheduler resume remains failed/uncovered (.405)
- No other model/precision/world size or long resume sequence
- No claim that hot-cache stop condition was satisfied

### DEPLOY-MULTILORA-QWEN

public Swift InferClient adapter ID first then base ID on local Qwen2-0.5B; explicit adapter path and __base__ resolution, 336/336 exact checkpoint adapter tensor values on cuda:0, 626/626 model parameters cuda:0, all finite, fallback delta0

- Agent7B/vLLM backend absent and untested
- Tool semantics, adapter output quality, production network/auth not tested

### Swift InferClient base stream/InferStats

Public Swift InferClient stream=True local Qwen2.5-1.5B Transformers Jittor CUDA, 5 nonempty deltas, terminal stop, per-chunk usage terminal 25/15/40 equal InferStats, 338 CUDA parameters, fallback delta0

- Qwen3.5/vLLM/SGLang/LMDeploy backend and remote auth/network untested
- base+adapter routing, semantic answer quality not claimed

### Pure sigmoid DPO public Swift RLHF one-step CUDA

Public swift.rlhf_main pure loss_type=sigmoid FP32 LoRA on local Qwen2-0.5B, one optimizer step, finite nonzero adapter gradient/update, base unchanged, checkpoint-1 and fresh public inference reload, training/reload fallback delta0

- one-step bounded regression; no quality/convergence claim
- FSDP2 .406 independent accepted evidence untouched; .407/.408 failures preserved

### Public OpenAI SDK tool-result roundtrip on Swift Transformers CUDA

Public OpenAI SDK two-request assistant tool_calls then exact matching role=tool tool_call_id then assistant continuation/usage through Swift TransformersEngine on local Qwen2.5-1.5B; 338 CUDA:0 parameters, RTX4090, fallback delta0

- Agent7B/vLLM and external tool semantics/answer quality not covered
- .283/.285 failed steps preserved; dynamic jittor.lock metadata changed but no new JIT signatures or core change

### Public Swift InferClient infer_async nonstream two-request CUDA

Public InferClient.infer_async nonstream two requests via asyncio.gather on local Qwen2.5-1.5B TransformersEngine Jittor CUDA; GET models and both POST HTTP200, distinct IDs, nonempty contents, finish=stop, usage each25/15/40, 338 CUDA parameters, fallback delta0

- does not establish server-side parallel scheduling
- vLLM/Qwen3.5 and remote auth/network untested
- .287/.289/.291 failed original steps preserved; .284 separate stream acceptance

### T04 public Swift KTO FP32 one-step

Public Swift KTOTrainer FP32 local Qwen2-0.5B, one real CUDA optimizer step, finite nonzero LoRA gradient/update, base unchanged, checkpoint-1 and separate fresh CUDA reload, fallback0, exact loaded core

- One local two-row fixture and one optimizer step
- No broad KTO quality or convergence claim
- Historical 157625 NaN, .410/.411 audit failures preserved

### T04 public Swift CPO FP32 one-step

public Swift rlhf_main→CPOTrainer, local Qwen2-0.5B, FP32, one GPU, one optimizer step; sigmoid CPO loss matches reference; finite nonzero LoRA gradient/update, 336 finite checkpoint tensors, fresh CUDA reload, fallback0

- Original 7B/BF16/two-GPU/DeepSpeed/remote preference dataset not covered
- No trajectory/quality/convergence inference
- Prior .413 FAILED retained

### T04 public Swift SimPO FP32 one-step

public Swift rlhf_main simpo normalization to real TRL SimPO branch in CPOTrainer; local Qwen2-0.5B FP32 one GPU one optimizer step; reference loss, finite nonzero LoRA gradients/update, 336 finite checkpoint tensors, fresh CUDA reload, fallback0

- Original example Qwen2.5-3B/BF16/two-GPU/DeepSpeed/remote preference dataset uncovered
- No convergence or quality inference
- CPO/DPO/KTO passed cases not rerun

### BOFT public Trainer numerical parity and C++ device guard

Qwen2-0.5B FP32, one q_proj, two butterfly factors, one SGD update; independent saved native arrays, 28 C++ regressions including six real two-GPU guards; 12 warm forward/backward checks, fallback0. Personal cuda06ec09fbf push verified.

- Task-local PEFT two-line API variant; not whole official model/script or multi-step BOFT coverage.
- Original Adapter activation tests are a separate workflow and are not accepted here.

### Public Swift GKD/OPSD three-seed training and checkpoint restore

Local Qwen2.5-1.5B FP32 LoRA, public GKD/OPSD, three seeds with three steps each; seed0 checkpoint3 restored to step4; 112/112 finite nonzero gradients and updates; fallback delta0.

- No convergence or generalization claim; only ten bounded optimizer steps over two local arithmetic rows.
- No OpenThoughts remote dataset download or broad-corpus evaluation; exact plugin is imported and its preprocessing contract is directly exercised on the local rows.
- No multi-GPU, vLLM, BF16, long-run stability, throughput, or full checkpoint recovery of optimizer/scheduler progression beyond the one-step seed-0 resume.
- Existing job 3008 remains the loss/gradient unit-path evidence and is not repeated.
- No changes to the shared formal-downstream worktree, global pin, unified main, or ledger; all runner/test/evidence files are task-local.
- Inference is limited to the exact one-GPU FP32 public GKD/OPSD test fixture and pinned candidate versions; it does not establish the general cause of all prior NaNs, a shared attention-core bug, BF16/FP16 support, convergence, or large-dataset behavior.
