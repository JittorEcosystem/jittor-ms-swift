"""Discover official tests, public CLI entries and complete example task directories.

The locked source-tree contains examples even when the runtime-only snapshot does
not vendor them. Script files are task candidates; helpers remain attached to the
same task and do not become standalone support claims.
"""
import ast
import json
from pathlib import PurePosixPath
from upstream_inventory import SNAPSHOT, ROOT

GROUP_TITLES = {
    'tests': {'zh': '官方测试', 'en': 'Official tests'},
    'examples': {'zh': '公开 CLI', 'en': 'Public CLI'},
    'example_tasks': {'zh': '官方示例任务', 'en': 'Official example tasks'},
}

# Longest-prefix grouping keeps model/device/launch variants in their task.
TASK_ROOTS = (
    'examples/app',
    'examples/custom',
    'examples/deploy',
    'examples/deploy/agent',
    'examples/deploy/bert',
    'examples/deploy/embedding',
    'examples/deploy/lora',
    'examples/deploy/reranker',
    'examples/deploy/reward_model',
    'examples/deploy/seq_cls',
    'examples/eval/eval_url',
    'examples/eval/llm',
    'examples/eval/train_eval',
    'examples/eval/vlm',
    'examples/export',
    'examples/export/quantize',
    'examples/infer',
    'examples/infer/lmdeploy',
    'examples/infer/sglang',
    'examples/infer/transformers',
    'examples/infer/vllm',
    'examples/megatron',
    'examples/megatron/benchmark',
    'examples/megatron/dense',
    'examples/megatron/embedding',
    'examples/megatron/export',
    'examples/megatron/fp8',
    'examples/megatron/grpo',
    'examples/megatron/lora',
    'examples/megatron/mcore_bridge',
    'examples/megatron/moe',
    'examples/megatron/multimodal',
    'examples/megatron/reranker',
    'examples/megatron/seq_cls',
    'examples/notebook/qwen2_5-self-cognition',
    'examples/notebook/qwen2_5-vl-grounding',
    'examples/notebook/qwen2vl-ocr',
    'examples/ray/gkd',
    'examples/ray/grpo',
    'examples/sampler/distill',
    'examples/sampler/sample',
    'examples/train/agent',
    'examples/train/all_to_all',
    'examples/train/base_to_chat',
    'examples/train/cached_dataset',
    'examples/train/early_stop',
    'examples/train/embedding',
    'examples/train/flash_attention_3',
    'examples/train/full',
    'examples/train/grpo',
    'examples/train/liger',
    'examples/train/moe',
    'examples/train/multi-gpu',
    'examples/train/multi-node',
    'examples/train/multimodal',
    'examples/train/multimodal/rlhf',
    'examples/train/multimodal/rlhf/dpo',
    'examples/train/multimodal/rlhf/gkd',
    'examples/train/new_special_tokens',
    'examples/train/optimizer',
    'examples/train/packing',
    'examples/train/padding_free',
    'examples/train/plugins',
    'examples/train/predict_with_generate',
    'examples/train/pretrain',
    'examples/train/qlora',
    'examples/train/reranker',
    'examples/train/rft',
    'examples/train/seq_cls',
    'examples/train/sequence_parallel',
    'examples/train/streaming',
    'examples/train/think_model',
    'examples/ascend/activation_cpu_offload',
    'examples/models/deepseek_ocr',
    'examples/models/deepseek_vl2',
    'examples/models/gemma4',
    'examples/models/glm-4.6v',
    'examples/models/gpt_oss',
    'examples/models/hunyuan_ocr',
    'examples/models/internvl3',
    'examples/models/keye',
    'examples/models/llama4',
    'examples/models/minicpmv',
    'examples/models/nemotron',
    'examples/models/ovis2',
    'examples/models/paddle_ocr',
    'examples/models/qwen3_5',
    'examples/models/qwen3_next',
    'examples/models/qwen3_omni',
    'examples/models/qwen3_tts',
    'examples/models/qwen3_vl',
    'examples/train/tuners/adalora',
    'examples/train/tuners/adapter',
    'examples/train/tuners/boft',
    'examples/train/tuners/bone',
    'examples/train/tuners/dora',
    'examples/train/tuners/galore',
    'examples/train/tuners/lisa',
    'examples/train/tuners/llamapro',
    'examples/train/tuners/longlora',
    'examples/train/tuners/lora',
    'examples/train/tuners/lora-ga',
    'examples/train/tuners/neftune',
    'examples/train/tuners/olora',
    'examples/train/tuners/pissa',
    'examples/train/tuners/qlora',
    'examples/train/tuners/reft',
    'examples/train/tuners/unsloth',
    'examples/train/rlhf/dpo',
    'examples/train/rlhf/gkd',
    'examples/train/rlhf/opsd',
    'examples/train/rlhf/ppo',
    'examples/train/rlhf/rm',
    'examples/megatron/rlhf/dpo',
    'examples/megatron/rlhf/gkd',
    'examples/megatron/rlhf/kto',
    'examples/megatron/rlhf/rm',
)

# Chip and launcher variants attach to the underlying task, not separate rows.
ALIASES = {
    'examples/ascend/deploy': 'examples/deploy',
    'examples/ascend/grpo/fsdp2': 'examples/train/grpo',
    'examples/ascend/grpo/megatron': 'examples/megatron/grpo',
    'examples/ascend/infer/vllm': 'examples/infer/vllm',
    'examples/ascend/megatron': 'examples/megatron',
    'examples/ascend/multi-node/megatron': 'examples/megatron',
    'examples/megatron/multi-node': 'examples/megatron',
    'examples/yaml/deepspeed': 'examples/train/multi-gpu',
    'examples/yaml/megatron': 'examples/megatron',
}
# Scripts outside task directories are assigned after reviewing their pinned commands.
# Exact matches prevent new workflows from silently entering an umbrella task.
# Independent algorithms with no upstream task directory use their real script.
FLAT_TASKS = {
    'examples/train/rlhf/cpo.sh',
    'examples/train/rlhf/kto.sh',
    'examples/train/rlhf/mpo.sh',
    'examples/train/rlhf/orpo.sh',
    'examples/train/rlhf/simpo.sh',
}

SCRIPT_TASKS = {
    'examples/ascend/train/qwen3/qwen3_lora_deepspeed.sh': 'examples/train/tuners/lora',
    'examples/ascend/train/qwen3/qwen3_lora_fsdp/train.sh': 'examples/train/tuners/lora',
    'examples/ascend/train/qwen3/qwen3_lora_megatron.sh': 'examples/megatron/lora',
    'examples/ascend/train/qwen3_5/qwen3_5_full_grpo_megatron.sh': 'examples/megatron/grpo',
    'examples/ascend/train/qwen3_5/qwen3_5_lora_fsdp2.sh': 'examples/train/tuners/lora',
    'examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_fsdp2.sh': 'examples/train/grpo',
    'examples/ascend/train/qwen3_5/qwen3_5_lora_grpo_megatron.sh': 'examples/megatron/grpo',
    'examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu.sh': 'examples/megatron/lora',
    'examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu_a3.sh': 'examples/megatron/lora',
    'examples/ascend/train/qwen3_5/qwen3_lora_megatron_npu_a5.sh': 'examples/megatron/lora',
    'examples/ascend/train/qwen3_next/qwen3_next_megatron.sh': 'examples/megatron/lora',
    'examples/ascend/train/qwen3_omni/qwen3_omni_full_mindspeed.sh': 'examples/megatron/multimodal',
    'examples/ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A3.sh': 'examples/megatron/multimodal',
    'examples/ascend/train/qwen3_omni/qwen3_omni_lora_megatron_A5.sh': 'examples/megatron/multimodal',
    'examples/ascend/train/qwen3_vl/moe_full_mindspeed.sh': 'examples/megatron/multimodal',
    'examples/train/infer.sh': 'examples/infer',
    'examples/train/lora_sft.sh': 'examples/train/tuners/lora',
    'examples/train/on_policy_distillation.sh': 'examples/train/grpo',
}

# These broad roots own only direct scripts; their child tasks must be classified.
DIRECT_ONLY = {'examples/megatron'}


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
    names = json.loads((ROOT / 'support/tasks.json').read_text())
    groups = {}
    for path in sorted(paths):
        if not example_candidate(path):
            continue
        owners = [root for root in TASK_ROOTS if path.startswith(root + '/')
                  and (root not in DIRECT_ONLY or str(PurePosixPath(path).parent) == root)]
        aliases = [root for root in ALIASES if path.startswith(root + '/')]
        if path in FLAT_TASKS:
            root = path
        elif path in SCRIPT_TASKS:
            root = SCRIPT_TASKS[path]
        elif aliases:
            root = ALIASES[max(aliases, key=len)]
        elif owners:
            root = max(owners, key=len)
        else:
            raise ValueError('Unclassified official example task: ' + path)
        groups.setdefault(root, []).append(path)
    return [dict(id='official:example_tasks:' + root, group='example_tasks',
                 category=('official_example_script' if root in FLAT_TASKS else 'official_example_directory'),
                 description_zh=names[root]['zh'],
                 description_en=names[root]['en'], task_path=root,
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
