"""Discover official tests, public CLI entries and complete example task directories.

The locked source-tree contains examples even when the runtime-only snapshot does
not vendor them. Script files are task candidates; helpers remain attached to the
same task and do not become standalone support claims.
"""
import ast
from pathlib import PurePosixPath
from upstream_inventory import SNAPSHOT

GROUP_TITLES = {
    'tests': {'zh': '官方测试', 'en': 'Official tests'},
    'examples': {'zh': '公开 CLI', 'en': 'Public CLI'},
    'example_tasks': {'zh': '官方示例任务', 'en': 'Official example tasks'},
}

# Longest-prefix grouping keeps model/device/launch variants in their task.
TASKS = {
    'examples/app': ('交互式应用', 'Interactive applications'),
    'examples/custom': ('自定义模型、数据集与模板', 'Custom models, datasets and templates'),
    'examples/deploy': ('模型服务部署', 'Model serving'),
    'examples/deploy/agent': ('Agent 服务部署', 'Agent serving'),
    'examples/deploy/bert': ('BERT 服务部署', 'BERT serving'),
    'examples/deploy/embedding': ('向量嵌入服务', 'Embedding serving'),
    'examples/deploy/lora': ('LoRA 服务部署', 'LoRA serving'),
    'examples/deploy/reranker': ('重排序服务', 'Reranker serving'),
    'examples/deploy/reward_model': ('奖励模型服务', 'Reward-model serving'),
    'examples/deploy/seq_cls': ('序列分类服务', 'Sequence-classification serving'),
    'examples/eval/eval_url': ('在线服务评估', 'Online endpoint evaluation'),
    'examples/eval/llm': ('语言模型评估', 'Language-model evaluation'),
    'examples/eval/train_eval': ('训练与评估联动', 'Training with evaluation'),
    'examples/eval/vlm': ('视觉语言模型评估', 'Vision-language evaluation'),
    'examples/export': ('权重合并与模型导出', 'Weight merging and model export'),
    'examples/export/quantize': ('模型量化导出', 'Quantized model export'),
    'examples/infer': ('模型推理示例', 'Model inference examples'),
    'examples/infer/lmdeploy': ('LMDeploy 推理', 'LMDeploy inference'),
    'examples/infer/sglang': ('SGLang 推理', 'SGLang inference'),
    'examples/infer/transformers': ('Transformers 推理', 'Transformers inference'),
    'examples/infer/vllm': ('vLLM 推理', 'vLLM inference'),
    'examples/megatron': ('Megatron 预训练与微调', 'Megatron pretraining and fine-tuning'),
    'examples/megatron/benchmark': ('Megatron 训练测速', 'Megatron training benchmarks'),
    'examples/megatron/dense': ('Megatron 稠密模型训练', 'Megatron dense-model training'),
    'examples/megatron/embedding': ('Megatron 向量嵌入训练', 'Megatron embedding training'),
    'examples/megatron/export': ('Megatron 权重转换', 'Megatron checkpoint conversion'),
    'examples/megatron/fp8': ('Megatron FP8 训练', 'Megatron FP8 training'),
    'examples/megatron/grpo': ('Megatron GRPO 强化学习', 'Megatron GRPO training'),
    'examples/megatron/lora': ('Megatron LoRA 微调', 'Megatron LoRA fine-tuning'),
    'examples/megatron/mcore_bridge': ('Megatron Bridge 全参及 LoRA 微调', 'Megatron Bridge full and LoRA fine-tuning'),
    'examples/megatron/moe': ('Megatron MoE 训练', 'Megatron MoE training'),
    'examples/megatron/multimodal': ('Megatron 多模态训练', 'Megatron multimodal training'),
    'examples/megatron/reranker': ('Megatron 重排序训练', 'Megatron reranker training'),
    'examples/megatron/seq_cls': ('Megatron 序列分类训练', 'Megatron sequence-classification training'),
    'examples/notebook/qwen2_5-self-cognition': ('自我认知微调 Notebook', 'Self-cognition fine-tuning notebooks'),
    'examples/notebook/qwen2_5-vl-grounding': ('视觉定位 Notebook', 'Visual grounding notebook'),
    'examples/notebook/qwen2vl-ocr': ('文字识别 Notebook', 'OCR notebooks'),
    'examples/ray/gkd': ('Ray 调度的 Megatron GKD 蒸馏', 'Ray-orchestrated Megatron GKD distillation'),
    'examples/ray/grpo': ('Ray 调度的 Megatron GRPO 训练', 'Ray-orchestrated Megatron GRPO training'),
    'examples/sampler/distill': ('蒸馏数据采样', 'Distillation data sampling'),
    'examples/sampler/sample': ('模型生成数据采样', 'Model-generated data sampling'),
    'examples/train': ('训练入门与在线蒸馏', 'Training basics and on-policy distillation'),
    'examples/train/agent': ('Agent 微调与损失加权', 'Agent fine-tuning and loss weighting'),
    'examples/train/all_to_all': ('All-to-all 并行训练', 'All-to-all parallel training'),
    'examples/train/base_to_chat': ('基础模型对话微调', 'Base-to-chat fine-tuning'),
    'examples/train/cached_dataset': ('缓存数据集训练', 'Cached-dataset training'),
    'examples/train/early_stop': ('早停训练', 'Early-stopping training'),
    'examples/train/embedding': ('向量嵌入模型训练', 'Embedding-model training'),
    'examples/train/flash_attention_3': ('FlashAttention 3 训练', 'FlashAttention 3 training'),
    'examples/train/full': ('全参数微调', 'Full-parameter fine-tuning'),
    'examples/train/grpo': ('GRPO 强化学习', 'GRPO reinforcement learning'),
    'examples/train/liger': ('Liger 加速训练', 'Liger-accelerated training'),
    'examples/train/moe': ('MoE 模型训练', 'MoE model training'),
    'examples/train/multi-gpu': ('多卡分布式训练', 'Multi-GPU distributed training'),
    'examples/train/multi-node': ('多机分布式训练', 'Multi-node distributed training'),
    'examples/train/multimodal': ('多模态微调', 'Multimodal fine-tuning'),
    'examples/train/multimodal/rlhf': ('多模态偏好优化', 'Multimodal preference optimization'),
    'examples/train/multimodal/rlhf/dpo': ('多模态 DPO 训练', 'Multimodal DPO training'),
    'examples/train/multimodal/rlhf/gkd': ('多模态 GKD 蒸馏', 'Multimodal GKD distillation'),
    'examples/train/new_special_tokens': ('新增特殊 token 微调', 'Fine-tuning with new special tokens'),
    'examples/train/optimizer': ('自定义优化器训练', 'Training with custom optimizers'),
    'examples/train/packing': ('序列打包训练', 'Sequence-packed training'),
    'examples/train/padding_free': ('无填充训练', 'Padding-free training'),
    'examples/train/plugins': ('训练插件扩展', 'Training plugin extensions'),
    'examples/train/predict_with_generate': ('生成式训练评估', 'Generation-based training evaluation'),
    'examples/train/pretrain': ('持续预训练', 'Continued pretraining'),
    'examples/train/qlora': ('量化 LoRA 微调', 'Quantized LoRA fine-tuning'),
    'examples/train/reranker': ('重排序模型训练', 'Reranker training'),
    'examples/train/rft': ('拒绝采样微调', 'Rejection-sampling fine-tuning'),
    'examples/train/rlhf': ('其他偏好优化算法', 'Additional preference-optimization methods'),
    'examples/train/seq_cls': ('分类与回归训练', 'Classification and regression training'),
    'examples/train/sequence_parallel': ('序列并行训练', 'Sequence-parallel training'),
    'examples/train/streaming': ('流式数据训练', 'Streaming-data training'),
    'examples/train/think_model': ('推理模型微调', 'Reasoning-model fine-tuning'),
    'examples/ascend/activation_cpu_offload': ('激活值 CPU 卸载训练', 'Activation CPU-offloaded training'),
}
for family in ('deepseek_ocr', 'deepseek_vl2', 'gemma4', 'glm-4.6v', 'gpt_oss', 'hunyuan_ocr', 'internvl3', 'keye', 'llama4', 'minicpmv', 'nemotron', 'ovis2', 'paddle_ocr', 'qwen3_5', 'qwen3_next', 'qwen3_omni', 'qwen3_tts', 'qwen3_vl'):
    name = {'deepseek_ocr': 'DeepSeek-OCR', 'deepseek_vl2': 'DeepSeek-VL2', 'gemma4': 'Gemma 4', 'glm-4.6v': 'GLM-4.6V', 'gpt_oss': 'GPT-OSS', 'hunyuan_ocr': 'Hunyuan-OCR', 'internvl3': 'InternVL3', 'keye': 'Keye', 'llama4': 'Llama 4', 'minicpmv': 'MiniCPM-V', 'nemotron': 'Nemotron', 'ovis2': 'Ovis2', 'paddle_ocr': 'PaddleOCR', 'qwen3_5': 'Qwen3.5', 'qwen3_next': 'Qwen3-Next', 'qwen3_omni': 'Qwen3-Omni', 'qwen3_tts': 'Qwen3-TTS', 'qwen3_vl': 'Qwen3-VL'}[family]
    TASKS['examples/models/' + family] = (name + ' 模型示例', name + ' model examples')
for tuner in ('adalora', 'adapter', 'boft', 'bone', 'dora', 'galore', 'lisa', 'llamapro', 'longlora', 'lora', 'lora-ga', 'neftune', 'olora', 'pissa', 'qlora', 'reft', 'unsloth'):
    TASKS['examples/train/tuners/' + tuner] = (tuner + ' 高效微调', tuner + ' efficient fine-tuning')
for parent, methods in (('train', ('dpo', 'gkd', 'opsd', 'ppo', 'rm')), ('megatron', ('dpo', 'gkd', 'kto', 'rm'))):
    for method in methods:
        name = {'ppo': ('PPO 强化学习', 'PPO reinforcement learning'), 'rm': ('奖励模型训练', 'Reward-model training'), 'gkd': ('GKD 知识蒸馏', 'GKD knowledge distillation'), 'opsd': ('OPSD 在线策略蒸馏', 'OPSD on-policy distillation')}.get(method, (method.upper() + ' 偏好优化', method.upper() + ' preference optimization'))
        TASKS['examples/' + parent + '/rlhf/' + method] = tuple(('Megatron ' if parent == 'megatron' else '') + value for value in name)

# Chip and launcher variants attach to the underlying task, not separate rows.
ALIASES = {
    'examples/ascend/deploy': 'examples/deploy',
    'examples/ascend/grpo/fsdp2': 'examples/train/grpo',
    'examples/ascend/grpo/megatron': 'examples/megatron/grpo',
    'examples/ascend/infer/vllm': 'examples/infer/vllm',
    'examples/ascend/megatron': 'examples/megatron',
    'examples/ascend/multi-node/megatron': 'examples/megatron',
    'examples/ascend/train': 'examples/train',
    'examples/megatron/multi-node': 'examples/megatron',
    'examples/yaml/deepspeed': 'examples/train/multi-gpu',
    'examples/yaml/megatron': 'examples/megatron',
}
# These broad roots own only direct scripts; their child tasks must be classified.
DIRECT_ONLY = {'examples/train', 'examples/megatron', 'examples/train/rlhf'}


def runnable(path):
    tree = ast.parse(path.read_text())
    return any(isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
               and any(isinstance(x, ast.Name) and x.id == '__name__' for x in ast.walk(node.test))
               and any(isinstance(x, ast.Constant) and x.value == '__main__' for x in ast.walk(node.test))
               for node in tree.body)


def example_candidate(path):
    p = PurePosixPath(path)
    return (path.startswith('examples/') and p.suffix in ('.py', '.sh', '.ipynb')
            and p.name not in ('__init__.py', 'setup.py', 'conftest.py')
            and not {'__pycache__', '.ipynb_checkpoints'} & set(p.parts))


def example_tasks(paths):
    groups = {}
    for path in sorted(paths):
        if not example_candidate(path):
            continue
        owners = [root for root in TASKS if path.startswith(root + '/')
                  and (root not in DIRECT_ONLY or str(PurePosixPath(path).parent) == root)]
        aliases = [root for root in ALIASES if path.startswith(root + '/')]
        if aliases:
            root = ALIASES[max(aliases, key=len)]
        elif owners:
            root = max(owners, key=len)
        else:
            raise ValueError('Unclassified official example task: ' + path)
        groups.setdefault(root, []).append(path)
    return [dict(id='official:example_tasks:' + root, group='example_tasks',
                 category='official_example_directory', description_zh=TASKS[root][0],
                 description_en=TASKS[root][1], task_path=root,
                 sources=sources, discovery_ids=sources)
            for root, sources in sorted(groups.items())]


def discover(catalog, paths):
    rows = []
    public_cli = {
        ('swift/cli/_megatron/' if axis['axis'] == 'megatron_cli' else 'swift/cli/') + member['name'].replace('-', '_') + '.py'
        for axis in catalog['axes'] if axis['axis'] in ('cli', 'megatron_cli') for member in axis['members']}
    for path in sorted(paths):
        if path in catalog['official_test_files']:
            group = 'tests'
        elif path in public_cli and path.endswith('.py') and (SNAPSHOT / 'source' / path).is_file() and runnable(SNAPSHOT / 'source' / path):
            group = 'examples'
        else:
            continue
        rows.append(dict(id='official:' + group + ':' + path, group=group,
                         category='official_test' if group == 'tests' else 'official_script',
                         description_zh=path, description_en=path, sources=[path], discovery_ids=[path]))
    return rows + example_tasks(paths)
