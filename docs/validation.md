# 验证记录

[中文](validation.md) · [English](validation.en.md)

单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。

按任务和芯片查看代表配置与验证结果。

[支持范围](support.md) · [测试说明](testing.md)

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-lora"></a>

## LoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 已验证tiny Llama FP32公开LoRA保存/新进程恢复：13项通过、183跨后端数组最大差9.54e-7；正式任务分支host162项通过，交付分支5项事件反例回归通过。；另记录CUDA-16 Qwen2-0.5B FP32 LoRA+NEFTune alpha5三步同噪声对照通过（5727项0失败，336张量更新），不扩展全任务支持。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 CUDA-16 本项仅覆盖单卡 Qwen2-0.5B FP32/LoRA rank 8、alpha 5 的三步 NEFTune；恢复、其他模型/精度/多卡和新仓包全库支持均未验证。测试 runner 使用新仓源码 checkout + 用户保留 observer 哈希，运行时 core/compat 来自独立任务 overlay VCS commit；本仓 package 是从该源码路径执行版本检查，并非 wheel 安装验收。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-full"></a>

## 全参数微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 用户确认且总控复核通过；三种子各三步限定L2/L3验收，最大误差4.77e-7；已整合1f1522d | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 公开 SFT 20 步；21 个参数与原生 checkpoint 对照，无非有限值或 key/shape/dtype 差异，loss 下降，fallback 0。；源码：6d7b338e5860b8e1247d1fe63b8a61f9a292b765 + f7d97aa7e5851f315132011cf92d58b8a2515160 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不能只凭base提交声称通过；完整恢复和当前版本仍需检查 |

<a id="examples-train-qlora"></a>

## 量化 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/qlora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | NF4、double quant、checkpoint组合及真实更新 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo"></a>

## GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen GRPO；KL、奖励缩放/裁剪、dynamic sampling、BNPO/Dr.GRPO及局部数学 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 公开 GRPO 12 步，28/28 参数改变、真实梯度与生成奖励记录、fallback 0。；源码：70eb1f036217de3d6703c17636d74a4519a4c802 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | PPO新进程恢复、大模型和新配置仍需独立验证 |

<a id="examples-train-rlhf-dpo"></a>

## DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/dpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen DPO sigmoid/IPO；2026-11-09补登记：纯sigmoid DPO单步与重载（161087.409）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。；本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 原生 Torch-NPU 与严格 ACL 公开三步训练已对照；固定输入与参数、梯度/更新及零回退记录保留。；源码：运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不免除DPO完整恢复、长程/真实尺寸/其他优化器验证 |

<a id="examples-train-rlhf-rm"></a>

## 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/rm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen RM；margin、centering、AdamW、累积与eval | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 已完成有界训练；补充 checkpoint-3→6 恢复，21 个参数、AdamW、global_step 和 scheduler 有收据，fallback 0。；源码：b80f5e0f30c39bfae97b2b576f1fbe5945111743 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 其他模型、源版本、卡数和严格轨迹等价不继承 |

<a id="examples-train-rlhf-ppo"></a>

## PPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/ppo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen PPO训练与后续单进程恢复 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 12 步公开训练，21/21 policy 参数改变，12 个完整 checkpoint，fallback 0。；源码：b80f5e0f30c39bfae97b2b576f1fbe5945111743 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | PPO新进程恢复、大模型和新配置仍需独立验证 |

<a id="examples-train-rlhf-gkd"></a>

## GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/gkd)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen GKD本地冻结教师/混合loss；另有top-k/full-vocab组件 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| NVIDIA / CUDA | 2026-11-18：Qwen2-0.5B、FP32、LoRA、离线4行，full-vocab 与 top-k16 各1步；独立CUDA checkpoint重载 | 验证通过 | [188171.121 原件与哈希](cuda-evidence/public-swift-gkd-188171-121.md) · [原测试脚本](../tools/cuda_validation/gkd/README.md) | 仅所列两个单步配置；未运行完整上游测试、较大模型或多卡训练；188171.117 失败保留。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 公开 GKD 12 步，本地冻结教师，21/21 参数改变，dataset/on-policy 分支有梯度，fallback 0。；源码：70eb1f036217de3d6703c17636d74a4519a4c802 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | PPO新进程恢复、大模型和新配置仍需独立验证 |

<a id="examples-infer"></a>

## 语言模型推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | TinyLlama/Qwen生成、KV、batch、beam、static cache和流式接口；2026-11-09补登记：公开swift infer命令（161535.257）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。；本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| NVIDIA / CUDA | 2026-11-18：Qwen2.5-1.5B-Instruct 本地两行数据集，公开 `swift infer --val_dataset --stream true`，TransformersEngine/Jittor CUDA；188171.148 严格 pytest 1 通过、fallback 0。 | 限定验证通过 | [原始证据与16项哈希](cuda-evidence/public-swift-infer-dataset-188171-148.md) · [可移植原测试脚本](../tools/cuda_validation/swift_infer_dataset_v6/README.md) | 仅本地两行适配配置；上游远端 Qwen2-7B/Alpaca、完整原测试、其他后端与模型语义质量未验收。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | Qwen3 0.6B 同请求公开推理；token 相同、106 个捕获事件数组相同、最大 logprob 差 3.58e-7；另有 batch2/top-k3/KV cache 配置。；源码：Qwen: 2fdaa978d2a955b2144e682d825b164670980e69 + 五文件 diff；sampling: b735e3ac21600c0a3cb9ae8dfe9bcb4900941c0d | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 新模型、其他引擎、部署、量化导出不继承 |

<a id="examples-infer-vllm"></a>

## vLLM 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/vllm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy"></a>

## 模型服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 旧通用模型服务对照；请求/流式协议与LoRA加载资产；2026-11-09补登记：HTTP聊天/流式/工具字段（161535.236）；OpenAI SDK聊天与流式客户端（161535.241）；Swift InferClient非流式客户端（161535.244）；OpenAI文本completion（161535.249）；InferClient流式与InferStats（161535.284）；SDK工具结果双请求往返（161535.290）；InferClient双请求异步非流式（161535.292）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。；本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-export-merge-lora-sh"></a>

## LoRA 权重合并

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/merge_lora.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | LoRA加载与合并导出旧证据 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 公开 adapter load 与 export/merged reload；4 个响应一致、25 个合并张量精确相同，fallback 0；另有 adapter-vs-merged logits 对照。；源码：0b872e5dd；38a8be407db33e3fee1890abe7310173b301d511 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 新模型、其他引擎、部署、量化导出不继承 |

<a id="examples-eval-llm"></a>

## 语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/llm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-pretrain"></a>

## 持续预训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/pretrain)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 对应算法已有Qwen历史公开训练配置与原始记录 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| NVIDIA / CUDA | 2026-11-18：Qwen2-0.5B、本地4行、FP32权重/FP16 autocast/LoRA；8次尝试、3次真实overflow跳步、5次更新及独立CUDA checkpoint重载 | 限定验证通过 | [188171.134 原件与哈希](cuda-evidence/public-swift-pretrain-188171-134.md) · [原测试脚本](../tools/cuda_validation/pretrain/README.md) | 原上游node未直接执行；其他模型、精度、多卡和完整官方测试未覆盖，既往失败保留。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 公开 PT 12 步，28/28 参数改变、12 步有效梯度、fallback 0。；源码：70eb1f036217de3d6703c17636d74a4519a4c802 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | PPO新进程恢复、大模型和新配置仍需独立验证 |

<a id="examples-train-multimodal"></a>

## 多模态联合微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-base-to-chat"></a>

## 基础模型对话微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/base_to_chat)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B Base公开LoRA SFT：3条训练样本、1步更新、336张量变化，真实label mask与保存checkpoint通过。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 同一作业分别覆盖两公开入口限定配置，不是两次独立实验；生成ROUGE/BLEU为0，不宣称质量。原SlurmFAILED因收尾验证器路径错误，修正后仅复核已有产物未重训；不覆盖OCR/VL、其他模型、恢复、性能或全局507742d pin。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-transformers"></a>

## Transformers 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/transformers)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 总控独立重算232/232数组通过，338参数哈希及来源核验通过；整合b188036，160项host及包检查通过；限定FP32单卡推理/KV验收完成 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | Qwen3 0.6B 同请求公开推理；token 相同、106 个捕获事件数组相同、最大 logprob 差 3.58e-7；另有 batch2/top-k3/KV cache 配置。；源码：Qwen: 2fdaa978d2a955b2144e682d825b164670980e69 + 五文件 diff；sampling: b735e3ac21600c0a3cb9ae8dfe9bcb4900941c0d | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 新模型、其他引擎、部署、量化导出不继承 |

<a id="examples-infer-sglang"></a>

## SGLang 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/sglang)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-lmdeploy"></a>

## LMDeploy 推理

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/lmdeploy)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-lora"></a>

## LoRA 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/lora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Jittor-ms-swift LoRA HTTP 服务：Swift 4.5.2 固定源码，Transformers deploy_main + Jittor Torch shim，RTX 4090、FP32 tiny Llama；6条固定请求的官方 HTTP InferClient 均成功且与直连 LoRA 文本一致，所有模型参数驻留 Jittor CUDA、fallback 增量为0，LoRA 改变下一token logits（最大绝对差0.00247645）。 另有 Slurm 157912 的官方 test_pt 节点通过：本地 tiny Llama/adapter 注入后，非流式与流式各完成一次；该次未复现 157866 间歇性空输出故障。 最新强化逐 token logprobs 回归（Slurm 158963）中，非流式通过；流式末尾 content token 缺少 logprobs，严格断言失败。；2026-11-09补登记：单LoRA适配器与base路由（161535.279）。仅对应收据所列本地配置。 | 最新适配回归失败；既有有限测试证据保留 | [配置与证据哈希](../support/accepted-configurations.json) | 仅覆盖给定 tiny Llama FP32 检查点、单卡、Swift Transformers HTTP 后端和6条固定请求；六条贪心输出文本均因早停相同，适配器生效由直接测得的下一 token logits 差异证明。vLLM 未安装；未覆盖其他模型规模、精度、服务后端或 compatibility pin 0a23c2410cf3571e15200466b4caf4019f90d8cf（实际运行 core/compat 为 fa124604ffbca11ec2236b647d0725621d5b1298）。 Slurm 157912 的聚焦官方节点通过，但未复现 157866 间歇性空输出；根因未明，不能据此宣称修复。 最新强化逐 token 流式 logprobs 断言在 Slurm 158963 失败：finish_reason=length 的末尾 content token 返回 logprobs=None；请求仍完成且 fallback 增量为0。根因未确认，修复未验证。；本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-app"></a>

## 交互式应用

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/app)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-export-quantize"></a>

## 模型量化导出

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/quantize)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-rlhf-opsd"></a>

## OPSD 在线策略蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/opsd)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2026-11-09补登记：OPSD三seed训练及新进程checkpoint恢复（161535.202）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-rlhf-cpo-sh"></a>

## CPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/cpo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 对应算法已有Qwen历史公开训练配置与原始记录 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 原生 Torch-NPU 与严格 ACL 公开三步训练已对照；固定输入与参数、梯度/更新及零回退记录保留。；源码：运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不免除DPO完整恢复、长程/真实尺寸/其他优化器验证 |

<a id="examples-train-rlhf-kto-sh"></a>

## KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/kto.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 对应算法已有Qwen历史公开训练配置与原始记录 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 原生 Torch-NPU 与严格 ACL 公开三步训练已对照；固定输入与参数、梯度/更新及零回退记录保留。；源码：运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不免除DPO完整恢复、长程/真实尺寸/其他优化器验证 |

<a id="examples-train-rlhf-mpo-sh"></a>

## MPO 混合偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/mpo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | MPO固定Qwen2-0.5B FP32/单偏好行，复用12000步原生/候选标量曲线通过用户批准的平台期及loss接近协议；新增真实公开RLHF一步pytest通过，fallback0。原严格张量/梯度失败保留。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅既有单行/单seed标量收敛及公开一步路径，非原官方节点/泛化/重载/多卡；保留原strict失败及155402身份解析失败，不宣称当前全局507通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-rlhf-orpo-sh"></a>

## ORPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/orpo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 对应算法已有Qwen历史公开训练配置与原始记录 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 原生 Torch-NPU 与严格 ACL 公开三步训练已对照；固定输入与参数、梯度/更新及零回退记录保留。；原生与严格 ACL 配对通过；308 个 LoRA 张量，训练 8 步后新进程到 12 步，924 个优化器状态项与 12 批数据核对，fallback 0。；源码：运行基线 0b872e5dd；训练源归属见 coverage/source 7f396c615; 6ef73a4351f7cbe4ddc6b296b56f6a75da59e8c6 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不免除DPO完整恢复、长程/真实尺寸/其他优化器验证; 其他模型、源版本、卡数和严格轨迹等价不继承 |

<a id="examples-train-rlhf-simpo-sh"></a>

## SIMPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rlhf/simpo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 对应算法已有Qwen历史公开训练配置与原始记录 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 原生与候选纯 SimPO 公开三步，cpo_alpha=0；loss/grad_norm 与指标对照，fallback 0。；源码：7f396c615 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不免除DPO完整恢复、长程/真实尺寸/其他优化器验证 |

<a id="examples-eval-train-eval"></a>

## 训练与评估联动

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/train_eval)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 新仓95a5953、core/compat507742d：公开SftArguments/sft_main完成Qwen2-0.5B LoRA五步训练，EvalScope1.14.1对GSM8K main/test完成10条零样本生成评估。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅限固定版本、五步训练及10条评估功能链路；20%不是模型质量结论。官方test_train_eval_loop未执行，不宣称该pytest、全库、其他模型、精度、数据集、性能或完整数值对齐通过；旧pin失败保留。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-eval-eval-url"></a>

## 在线服务评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/eval_url)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-eval-vlm"></a>

## 视觉语言模型评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/eval/vlm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-rlhf-dpo"></a>

## 多模态 DPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/dpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-rlhf-gkd"></a>

## 多模态 GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/gkd)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-embedding"></a>

## 向量嵌入模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/embedding)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 历史Qwen embedding训练资产（MRL/InfoNCE及mask/负例/eval）与新仓Qwen2-0.5B checkpoint-3单卡公开embedding推理；新仓用本地四行样例，仅重载和前向。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 新仓补验不训练，不复现官方 Qwen3-Embedding-0.6B/STSB 流程；不证明收敛、语义质量、排序质量或其他模型配置。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-reranker"></a>

## 重排序模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/reranker)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 生成式/普通reranker、listwise/pointwise及过滤/多负例边界 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-seq-cls"></a>

## 分类与回归训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/seq_cls)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 历史Qwen分类流程及双rank训练审计；新仓检查复用Qwen2-0.5B checkpoint-8完成单卡分类重载与有限logits前向，不训练。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | checkpoint重载不验证参数更新、收敛或历史双rank NCCL；只覆盖本配置和样例，不代表完整官方测试。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-agent"></a>

## Agent 微调与损失加权

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/agent)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-think-model"></a>

## 推理模型微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/think_model)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-cached-dataset"></a>

## 缓存数据集训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/cached_dataset)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 公开 swift export --to_cached_dataset true 导出4条样本，再由 swift sft --cached_dataset 读取并完成 Qwen2-0.5B 单卡 FP32 LoRA 两步训练；缓存分支确认调用，逐样本4个监督token，有限loss下降、grad_norm有限、192个LoRA张量更新。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅覆盖上述固定 Qwen2-0.5B、4条缓存样本、单卡 FP32 与两步配置；不覆盖其他模型、数据规模、FP16/BF16、融合优化器、checkpoint 保存/恢复、评估、分布式训练或当前 77236a 全局 pin。总体 CUDA 状态仍以 scope.json 的官方节点、逐节点驻留轨迹和独立 Torch 对照为准。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-early-stop"></a>

## 早停训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/early_stop)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2.5-1.5B-Instruct单卡BF16模型、FP32 LoRA：公开Swift早停回调在step3/12因评估指标稳定停止，3次真实评估；grad_norm日志标量兼容回归通过，LoRA-B从源码规定零初始化到非零更新。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅限上述固定配置和公开早停功能；作业Slurm FAILED真实保留，训练与回调已完成，递归查找修正后对已有产物离线验收通过。LoRA零初态依据实际配置及固定源码，没有独立训练前快照；196个B张量中193个非零，不声称全部张量更新。旧jittor_torch发行版8项RECORD因compat重叠覆盖而不匹配，不宣称全环境RECORD通过；不外推当前全局77236a配方、全库、数值对齐、恢复、多卡或性能。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-new-special-tokens"></a>

## 新增特殊 token 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/new_special_tokens)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B单卡FP32公开Swift SFT两步；新增token ID 151745，embedding行896个标量更新，checkpoint-2新进程CUDA重载及8-token生成通过，fallback为0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 只限上述Qwen2-0.5B、FP32、两步和固定3样本。原默认fp16=True时NaN梯度与未更新失败保留；显式fp16=False配置通过。此记录不授予其他模型、精度、多卡或当前全局77236a pin的运行支持，也不是完整官方单测通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-packing"></a>

## 序列打包训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/packing)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 同一旧公开配置明确packing=true、padding_free=true，含loss mask与分段SDPA | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | packing/padding_free=True，20 步、80 次 TND attention 调用；变长 segment 边界核对、16 参数更新、fallback 0。；源码：收据 7cfcc743d4637a9a7acedbb94d08e13430571e1a；源码归属 32a9372074e1173d818279bdcbccc05d4dabc28a | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 激活重算不等同断点恢复；FlashAttention3和长序列不继承 |

<a id="examples-train-padding-free"></a>

## 无填充训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/padding_free)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 同一旧公开配置明确packing=true、padding_free=true，含loss mask与分段SDPA | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | packing/padding_free=True，20 步、80 次 TND attention 调用；变长 segment 边界核对、16 参数更新、fallback 0。；源码：收据 7cfcc743d4637a9a7acedbb94d08e13430571e1a；源码归属 32a9372074e1173d818279bdcbccc05d4dabc28a | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 激活重算不等同断点恢复；FlashAttention3和长序列不继承 |

<a id="examples-train-predict-with-generate"></a>

## 生成式训练评估

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/predict_with_generate)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 同次SFT对独立留出样本实际生成8token、记录官方NLG指标与样本映射；原生成ID与指标序列化token分开。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 同一作业分别覆盖两公开入口限定配置，不是两次独立实验；生成ROUGE/BLEU为0，不宣称质量。原SlurmFAILED因收尾验证器路径错误，修正后仅复核已有产物未重训；不覆盖OCR/VL、其他模型、恢复、性能或全局507742d pin。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-rft"></a>

## 拒绝采样微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/rft)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-streaming"></a>

## 流式数据训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/streaming)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 新增真实公开Swift streaming SFT CUDA pytest，固定Qwen2-0.5B FP32一批；输入/labels匹配、loss有限、168参数更新，fallback0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅本地Qwen2-0.5B FP32/单卡/单步/num_workers=0/固定首行；未覆盖多进程worker、跨epoch、多卡、checkpoint恢复、质量性能及流式HTTP推理；核心一元素共享epoch存储不宣称通用0D兼容。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-agent"></a>

## Agent 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/agent)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-bert"></a>

## BERT 服务部署

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/bert)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-embedding"></a>

## 向量嵌入服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/embedding)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-reranker"></a>

## 重排序服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reranker)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-reward-model"></a>

## 奖励模型服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/reward_model)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | CUDA-18：同一InternLM2-1.8B固定快照与请求通过Swift HTTP服务；GET /v1/models和POST /v1/chat/completions均成功，返回一条有限评分。HTTP与直接Jittor评分完全相同（绝对差0），server fallback=0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅覆盖同一模型revision、FP16、一个固定非流式请求、单服务进程和单张RTX 4090；未测多请求并发、流式响应、吞吐/延迟基准、模型热切换、多GPU或完整服务特性。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-deploy-seq-cls"></a>

## 序列分类服务

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/deploy/seq_cls)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-flash-attention-3"></a>

## FlashAttention 3 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/flash_attention_3)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-liger"></a>

## Liger 加速训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/liger)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Liger真实调用、GaLore非量化训练与optimizer协议 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-moe"></a>

## MoE 模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/moe)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 完整DeepSeek15.7B前向与末层LoRA一步；模型、token和oracle已保留 | 功能/历史成果已有；新仓测试待核 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-plugins"></a>

## 训练插件扩展

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/plugins)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-sampler-distill"></a>

## 蒸馏数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/distill)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-sampler-sample"></a>

## 模型生成数据采样

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/sampler/sample)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-custom"></a>

## 自定义模型、数据集与模板

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/custom)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ascend-activation-cpu-offload"></a>

## 激活值 CPU 卸载训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ascend/activation_cpu_offload)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-export-ollama-sh"></a>

## Ollama 模型导出

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/ollama.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 旧日志记录 Save Modelfile done，现存文件清单列出 411 字节 output/Modelfile。 | 直接复用导出流程；加载待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 生成文件的内容与加载仍需核对；没有 Ollama 服务或 NPU 端到端通过结论。 |

<a id="examples-export-push-to-hub-sh"></a>

## 模型发布到 Hub

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/export/push_to_hub.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-agent-py"></a>

## Agent 推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_agent.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-bert-py"></a>

## BERT 分类推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_bert.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-embedding-py"></a>

## 向量嵌入推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_embedding.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-grounding-py"></a>

## 视觉定位推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_grounding.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-mllm-py"></a>

## 多模态推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_mllm.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-reranker-py"></a>

## 重排序推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reranker.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-reward-model-py"></a>

## 奖励模型推理

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_reward_model.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | CUDA-18：InternLM2-1.8B奖励模型固定快照、FP16、单卡、一个固定对话；原生Torch与Jittor直接评分。原生0.489501953125，Jittor 0.48905426263809204，绝对差0.000447690486907959；候选fallback=0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅覆盖记录的模型revision、FP16、固定单条输入和单张RTX 4090；未验证其他输入/精度、批量或并发推理、多GPU、训练或整个官方示例目录。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-infer-demo-vllm-reasoning-parser-py"></a>

## 推理输出解析

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/infer/demo_vllm_reasoning_parser.py)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-audio-sh"></a>

## 音频模型微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/audio.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-caption-sh"></a>

## 图像描述微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/caption.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-grounding-sh"></a>

## 视觉定位微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/grounding.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-ocr-sh"></a>

## 文字识别微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/ocr.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-video-sh"></a>

## 视频理解微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/video.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-full-dft-sh"></a>

## DFT 动态微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/full/dft.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B单卡BF16公开full SFT启用DFT，四步有限loss、q_proj258459元素变化；固定logits原生/CUDA误差2.98e-8。DFT分派由实际配置与固定已安装源码验证，无动态hook事件。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅限该四行短样本BF16配置；原训练作业FAILED保留，独立产物验收153923通过且未重训。动态DFT分派捕获为0，不声称已动态观察调用或完整loss/梯度/参数跨后端对齐；只抽查q_proj更新，不声称所有参数变化。非全库测试、训练质量、性能、其他模型/精度/多卡/恢复或全局507742d支持。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multimodal-rlhf-kto-sh"></a>

## 多模态 KTO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multimodal/rlhf/kto.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-optimizer-muon-sh"></a>

## Muon 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muon.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32公开muon全参SFT三步、fallback0、290张量更新；独立原生CPU/候选CUDA固定梯度最大差0.00019410253（容差0.002）。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 固定梯度对照是原生CPU对候选CUDA，不是完整训练轨迹跨后端对齐；三步不证明质量或收敛。原训练Slurm FAILED保留，后续只复核同一checkpoint、未重训。Muon使用已批准的进程内非优化器loguru记录shim与local_repo_path测试适配；MuonClip使用锁定callback实际参数qk_clip_tau，不声称原示例旧参数名有效。无其他模型、多卡、性能或全任务支持声明。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-optimizer-muonclip-sh"></a>

## MuonClip 优化器训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/optimizer/muonclip.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32公开muonclip全参SFT三步、fallback0、290张量更新；独立原生CPU/候选CUDA固定梯度最大差3.176555e-05（容差0.002）。专属QK裁剪分支命中144次。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 固定梯度对照是原生CPU对候选CUDA，不是完整训练轨迹跨后端对齐；三步不证明质量或收敛。原训练Slurm FAILED保留，后续只复核同一checkpoint、未重训。Muon使用已批准的进程内非优化器loguru记录shim与local_repo_path测试适配；MuonClip使用锁定callback实际参数qk_clip_tau，不声称原示例旧参数名有效。无其他模型、多卡、性能或全任务支持声明。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | MuonClip 与 qkclip 配置各 20 步；16 参数更新、clip 调用和 qk 触发记录，fallback 0。；源码：32a9372074e1173d818279bdcbccc05d4dabc28a | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不自动覆盖独立Muon、Megatron Muon或恢复 |

<a id="examples-train-tuners-adalora"></a>

## AdaLoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adalora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | CUDA-13：Qwen2.5-1.5B-Instruct FP32 AdaLoRA，init_r=4/target_r=2/alpha=4，q/v，batch 1，sequence 64，dropout 0；原生Torch参考对照，3种子各3步，1182项配对指标/seed全部通过（atol=0.002, rtol=0.01）。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅限本记录所列585e测量快照、e94112c核心、ms-swift 4.5.2、Qwen2.5-1.5B FP32、6行固定数据及三种子各三步。后续下游HEAD e7b0559中的training-protocol.json与run_adalora_cuda.py不同，未由该运行覆盖；其他模型、精度、训练步数、启动方式及完整AdaLoRA官方CUDA任务状态仍未验证。此有限记录不提升scope.json中的任务级CUDA声明。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-adapter"></a>

## adapter 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/adapter)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 历史 Swift Adapter/LLaMAPro 配置；另在 Qwen2-0.5B FP32 下游 Adapter 激活、保存及独立 CUDA 重载完成 8 轮限定验证（188171.142） | 下游限定验证通过；历史结果保留，完整官方配置待核 | [188171.142 原始证据边界](cuda-evidence/adapter-mro67-188171-142.md) · [可移植测试脚本](../tools/cuda_validation/adapter_mro67/README.md) | 不覆盖未改动的上游 Swift Adapter 全套测试、其他模型/精度/设备或正式 151 目录整项；历史失败保留。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-boft"></a>

## boft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/boft)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 2026-11-09补登记：BOFT训练数值对照与C++双卡设备守卫（161535.155 / .174 / .184）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-bone"></a>

## bone 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/bone)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32公开BoNE三步，48个可训练BoNE张量每步更新、冻结底座不变、独立进程重载哈希一致；另新增CUDA单投影BoNE梯度/更新/冻结/保存恢复测试1passed、fallback0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | pytest是tiny单投影BoNE API回归，非官方原有用例、非Qwen完整训练轨迹对拍；Qwen三步/新进程恢复为另行真实功能证据。gradient_l2_by_step字段实为各张量abs().max()，不是L2。旧154430 pin失败保留。任务独立协议pin修正不外推当前全局版本或其他模型/精度/多卡。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-dora"></a>

## DoRA 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/dora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | CUDA-15：tiny LLaMA 2层 FP32 DoRA，rank 8 / alpha 16，q/v，batch 1，public Swift SFT 8步；仅 lora_dropout=0.0 的确定性配置通过冻结阈值评分（50项、0失败）。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅限报告所列 tiny LLaMA、FP32、rank/alpha、q/v、八步、RTX 4090/CUDA 13、Jittor/compat 2.0.2 与 lora_dropout=0.0。Swift 默认 0.05 的跨运行时轨迹仍失败；同 seed 不保证随机 mask 一致。该代表配置记录不授予全任务 CUDA 支持或其他模型/精度支持。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-galore"></a>

## GaLore 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/galore)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 已验收 Qwen2-0.5B FP32、单卡 RTX 4090、非量化 GaLore 两步训练与优化器协议；Liger调用及量化/低精度/多卡未覆盖。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅覆盖本回执记录的固定模型、FP32、单卡、rank 8 和非量化配置。Q-GaLore、FP16/BF16、多卡、性能/收敛及 Liger 调用未验证；不得据此推导整个训练任务或通用 CUDA 支持。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 20 步训练、16 参数更新、loss 下降，真实 SDPA 与梯度累积/clip 路径有观测，fallback 0。；源码：32a9372074e1173d818279bdcbccc05d4dabc28a | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 不自动覆盖独立Muon、Megatron Muon或恢复 |

<a id="examples-train-tuners-lisa"></a>

## lisa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lisa)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32、seed42三步公开LISA：每步激活2层并切换，非激活层不变、fallback0。2361字段按用户批准参数门槛0.02复核0失败，旧0.005门槛5失败保留。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 用户批准比较协议调整后，对已有结果事后复核；不是实现修复或重新训练。原Slurm FAILED与旧门槛失败保留。仅seed42三步，不声称3seed、其他模型/精度/恢复/多卡/性能或当前全局507742d pin通过。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-llamapro"></a>

## llamapro 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/llamapro)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32公开LLaMAPro新增2层至26层、三步训练；旧层288组哈希不变，两新增层均有梯度及更新；adapter在新进程重载并生成4条结果。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅该短样本候选配置，实际corefa124/compatf829，不是声明507742d。训练作业原FAILED为收尾adapter路径检查，独立reload通过未重训；新增层分别9/12及10/12参数变化，不声称每个参数变化或训练质量、数值跨后端对齐、其他模型、性能、多卡支持。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-longlora"></a>

## longlora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/longlora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-lora-ga"></a>

## lora-ga 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/lora-ga)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | Qwen2-0.5B FP32 LoRA-GA：168层真实权重梯度初始化、336因子三步SGD更新；新增checkpoint因子比较及新进程CUDA重载生成pytest通过。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 新增下游回归，非官方原始专项节点；既有507实现为完整SVD后截断q且忽略niter，本次仅修Vh方向，不宣称与Torch随机低秩SVD因子相同；只核weight梯度，不含bias。限定SGD三步、四行输入，无质量/性能/多卡/默认优化器声明。旧155067路径失败保留，补pytest复用原checkpoint未重训。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-neftune"></a>

## neftune 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/neftune)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 固定 Qwen2-0.5B FP32 单卡，三步公开 Swift SFT，三次噪声调用、样例与标签配对、有限损失和有效梯度及参数变化，fallback 增量为 0。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅 seed 2026、LoRA r8/alpha32/dropout0、NeFTune alpha5 与原三条样本。历史同噪声对照与本次 pytest 分别记录。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-olora"></a>

## olora 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/olora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | OLoRA公开初始化、FP32三步更新、保存并新进程重载；原1e-4门槛下独立node通过，实际最大logits误差8.10623e-5。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 新增下游回归，非原官方专项节点；限定既有Qwen2-.5B四行FP32配置。整批因PiSSA失败退出1，OLoRA独立通过；PiSSA仍待审，旧门槛失败与后续放宽条件通过分开，不授予PiSSA通过。不声称质量/性能/多卡。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-pissa"></a>

## pissa 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/pissa)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | PiSSA公开初始化与三步更新后保存转换，复用检查点的真实CUDA新进程加载/前向pytest在用户批准转换等价性门禁下通过；原最大误差1e-4门槛失败保留。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 新增下游转换等价性回归，复用原检查点、无重训；新协议经用户明确批准，原maxabs1e-4失败保留，新协议不冒充旧门槛通过。限定既有Qwen2-.5B四行FP32，无质量/性能/多卡声明。实际执行仓9e117有三个task文件覆盖，精确执行hash独立记录，不伪称全仓clean c56执行。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-reft"></a>

## reft 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/reft)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-tuners-unsloth"></a>

## unsloth 高效微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/tuners/unsloth)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-gspo-sh"></a>

## GSPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/gspo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-rloo-sh"></a>

## RLOO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/rloo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-reinforce-plus-plus-sh"></a>

## REINFORCE++ 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/reinforce_plus_plus.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-sapo-sh"></a>

## SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/sapo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-fipo-sh"></a>

## FIPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/fipo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-chord-sh"></a>

## CHORD 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/chord.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-grpo-internal-real-sh"></a>

## REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/grpo/internal/real.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-all-to-all"></a>

## All-to-all 并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/all_to_all)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-multi-gpu"></a>

## 多卡分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-gpu)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 双卡DDP恢复、FSDP2重算、规范optimizer键和NCCL InfoNCE；2026-11-09补登记：DDP＋device_map四卡训练（161183.176）。仅对应收据所列本地配置。 | 验证通过 | [配置与证据哈希](../support/accepted-configurations.json) | 仅登记原证据中的模型、精度、设备和源码版本；其他配置及当前固定版本的完整官方测试不由此推导通过。；本批不扩大为整目录支持；模型/精度/后端/长度及既有失败边界见26条逐项收据。 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 2 rank HCCL 分片 SFT 四步；两 rank loss 对应、各 13 个参数更新、fallback 0。；源码：ae5561a0656ee5e3c985784eb0883f8f0b863ca9 | 直接复用；新仓测试待核 | [复用范围、源码版本与证据索引](../support/ascend-direct-reuse.json) | 该次无checkpoint；分片恢复、跨world-size、多机仍独立 |

<a id="examples-train-multi-node"></a>

## 多机分布式训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/multi-node)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-train-sequence-parallel"></a>

## 序列并行训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/train/sequence_parallel)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron"></a>

## Megatron 监督微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-dense"></a>

## Megatron 稠密模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/dense)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-embedding"></a>

## Megatron 向量嵌入训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/embedding)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-export"></a>

## Megatron 权重转换

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/export)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-fp8"></a>

## Megatron FP8 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/fp8)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-grpo"></a>

## Megatron GRPO 强化学习

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-lora"></a>

## Megatron LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/lora)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-mcore-bridge"></a>

## Megatron Bridge 全参及 LoRA 微调

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/mcore_bridge)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-moe"></a>

## Megatron MoE 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/moe)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-multimodal"></a>

## Megatron 多模态训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/multimodal)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-reranker"></a>

## Megatron 重排序训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/reranker)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-seq-cls"></a>

## Megatron 序列分类训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/seq_cls)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-rlhf-dpo"></a>

## Megatron DPO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/dpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-rlhf-gkd"></a>

## Megatron GKD 知识蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/gkd)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-rlhf-kto"></a>

## Megatron KTO 偏好优化

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/kto)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-rlhf-rm"></a>

## Megatron 奖励模型训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/rlhf/rm)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ray-gkd"></a>

## Ray 调度的 Megatron GKD 蒸馏

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/gkd)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-ray-grpo"></a>

## Ray 调度的 Megatron GRPO 训练

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/ray/grpo)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-pretrain-sh"></a>

## Megatron 预训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/pretrain.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-base-to-chat-sh"></a>

## Megatron 对话微调

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/base_to_chat.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-long-text-sh"></a>

## Megatron 长上下文训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/long_text.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-muon-sh"></a>

## Megatron Muon 优化

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/muon.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-grpo-sapo-sh"></a>

## Megatron SAPO 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/sapo.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-grpo-real-sh"></a>

## Megatron REAL 训练

[官方示例](https://github.com/modelscope/ms-swift/blob/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/grpo/real.sh)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-notebook-qwen2-5-self-cognition"></a>

## 自我认知微调 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-self-cognition)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-notebook-qwen2-5-vl-grounding"></a>

## 视觉定位 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2_5-vl-grounding)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-notebook-qwen2vl-ocr"></a>

## 文字识别 Notebook

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/notebook/qwen2vl-ocr)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-megatron-benchmark"></a>

## Megatron 训练测速

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/megatron/benchmark)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-deepseek-ocr"></a>

## DeepSeek-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_ocr)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-deepseek-vl2"></a>

## DeepSeek-VL2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/deepseek_vl2)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-gemma4"></a>

## Gemma 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gemma4)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-glm-4-6v"></a>

## GLM-4.6V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/glm-4.6v)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-gpt-oss"></a>

## GPT-OSS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/gpt_oss)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-hunyuan-ocr"></a>

## Hunyuan-OCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/hunyuan_ocr)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-internvl3"></a>

## InternVL3 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/internvl3)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-keye"></a>

## Keye 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/keye)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-llama4"></a>

## Llama 4 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/llama4)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-minicpmv"></a>

## MiniCPM-V 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/minicpmv)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-nemotron"></a>

## Nemotron 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/nemotron)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-ovis2"></a>

## Ovis2 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/ovis2)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-paddle-ocr"></a>

## PaddleOCR 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/paddle_ocr)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-qwen3-5"></a>

## Qwen3.5 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_5)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-qwen3-next"></a>

## Qwen3-Next 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_next)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-qwen3-omni"></a>

## Qwen3-Omni 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_omni)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-qwen3-tts"></a>

## Qwen3-TTS 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_tts)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="examples-models-qwen3-vl"></a>

## Qwen3-VL 模型示例

[官方示例](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/examples/models/qwen3_vl)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="execution-results"></a>

## 执行摘要

主机契约：835 通过，13 跳过。

尚未登记官方候选端执行。
