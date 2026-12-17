"""Inventory pinned example commands and render the RTX 4090 planning audit."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess

from task_sources import TASK_SOURCES
from upstream_inventory import ROOT


AUDIT = ROOT / 'support/cuda-4090-audit.json'
ESTIMATES = ROOT / 'support/cuda-4090-preflight-estimates.json'
OPTIONS = (
    'model', 'adapters', 'teacher_model', 'ref_model', 'reward_model', 'orm_model', 'prm_model',
    'tuner_type', 'rlhf_type', 'torch_dtype', 'optimizer', 'optim', 'quant_method', 'quant_bits',
    'deepspeed', 'teacher_deepspeed', 'fsdp', 'device_map', 'infer_backend', 'attn_impl',
    'attention_backend', 'fp8_recipe', 'vllm_mode', 'max_length', 'max_completion_length',
    'vllm_max_model_len', 'max_new_tokens', 'per_device_train_batch_size', 'micro_batch_size',
    'gradient_checkpointing', 'use_vllm', 'freeze_llm', 'freeze_vit', 'gradient_accumulation_steps',
    'gpu_memory_utilization', 'vllm_gpu_memory_utilization', 'gpus', 'num_machines', 'num_processes',
    'colocate_groups', 'sglang_tp_size', 'sglang_mem_fraction_static', 'sglang_context_length',
    'use_liger_kernel', 'lora_rank', 'lisa_activated_layers', 'use_galore', 'use_qgalore',
    'load_in_4bit', 'load_in_8bit', 'push_to_hub', 'use_megatron_fsdp',
)
OPTION = re.compile(r'^(?:' + '|'.join(OPTIONS) + r'|[\w]*(?:parallel_size|parallel_degree|offload[\w]*))$')
MODEL = re.compile(r'''(?i)["']((?:Qwen|OpenGVLab|BAAI|LLM-Research|ZhipuAI|zai-org|deepseek-ai|meta-llama|google|OpenBMB|openai-mirror|AI-ModelScope|modelscope|Shanghai_AI_Laboratory|swift|BEE-spoke-data|PaddlePaddle|microsoft|iic|Tencent-Hunyuan)/[^"'/\s]+)["']''')
LAUNCH = re.compile(r'\b(swift (?:sft|pt|rlhf|infer|deploy|eval|export|rollout|app|sample)|'
                    r'megatron (?:sft|pt|rlhf|infer|export)|torchrun|accelerate launch|'
                    r'DeepSpeed|(?:Transformers|Vllm|Sglang|Lmdeploy)Engine|'
                    r'(?:Sft|Infer|Deploy|RLHF|Export)Arguments)\b', re.I)
ENV = re.compile(r'''(?im)(?:\b(CUDA_VISIBLE_DEVICES|NPROC_PER_NODE|NNODES|WORLD_SIZE|NODE_RANK)\s*=\s*("[^"\n]*"|'[^'\n]*'|[^\s\\]+)|\[['"](CUDA_VISIBLE_DEVICES)['"]\]\s*=\s*(['"][^'"]*['"]))''')
YAML_PATH = re.compile(r'''[^\s"'=]+\.ya?ml\b''')
URL = re.compile(r'https?://\S+')

LABELS = {
    'blocked': ('资源不足', 'Insufficient hardware'),
    'repartition': ('原并行配置需调整', 'Original layout needs adjustment'),
    'multi_node': ('多机待确认', 'Multi-node allocation pending'),
    'candidate': ('可尝试适配', 'Adaptation candidate'),
    'preflight': ('尚无细估', 'Detailed sizing pending'),
    'plan': ('预计八卡内可试', 'Likely testable within eight GPUs'),
    'adjust': ('改配置后预计可试', 'Likely testable with configuration changes'),
    'watch': ('八卡内有起测方案，峰值待确认', 'Within-budget starting point, peak unconfirmed'),
    'unknown': ('缺关键参数，卡数未定', 'Key sizing inputs missing'),
    'external': ('入口无需本地 GPU', 'No local GPU for this entry'),
    'assets': ('按模型或输入确认', 'Depends on model or input'),
    'client': ('客户端或上游服务输入', 'Client or external service'),
    'retired': ('上游已弃用入口', 'Retired upstream entry'),
    'helper': ('辅助入口', 'Helper'),
    'host': ('无需 CUDA 资源', 'No CUDA required'),
    'other_device': ('其他设备原例', 'Example for another device'),
}
NOTES = {
    'candidate': ('模型和命令可静态识别，未发现八卡硬限制。按所列路径检查一次完整运行阶段的峰值。',
                  'The model and launch are identifiable with no evident eight-card blocker. Measure the peak through one complete run phase.'),
    'preflight': ('按列出的模型、精度、分片和输入预检最重阶段，包括优化器、生成或加载峰值。',
                  'Preflight the heaviest phase with the listed model, dtype, layout and inputs, including optimizer, generation or loading peaks.'),
    'assets': ('模型或 checkpoint 由调用方、配置或前序产物提供，卡数取决于解析后的资产。',
               'The model or checkpoint comes from caller input, config or a prior artifact. Size the resolved asset before assigning GPUs.'),
    'client': ('本入口发送请求或从服务读取结果。GPU 预算取决于对应服务端脚本或外部端点。',
               'This entry calls a service or reads its result. GPU sizing belongs to the server script or endpoint.'),
    'helper': ('作为插件、注册或处理入口使用。随调用它的工作流一起估算 GPU。',
               'This plugin, registration or processing entry inherits resource requirements from its caller.'),
    'retired': ('固定版本的脚本仅包含弃用说明，没有可执行训练命令。',
                'The pinned file contains a deprecation notice and no runnable training command.'),
    'host': ('命令显式在 CPU 上执行，或该入口只生成/发布文件。',
             'The command explicitly runs on CPU or this entry only produces or publishes files.'),
    'other_device': ('原脚本选择 Ascend 或其他设备运行栈，CUDA 另用同任务的对应入口。',
                     'The original entry selects Ascend or another device stack. Use a CUDA entry for the same task.'),
}


def unique(values):
    return list(dict.fromkeys(values))


def active_code(path, raw):
    if path.endswith('.ipynb'):
        cells = json.loads(raw)['cells']
        raw = '\n'.join(''.join(cell['source']) for cell in cells if cell['cell_type'] == 'code')
    return '\n'.join(line for line in raw.splitlines() if not line.lstrip().startswith('#'))


def config_paths(path, code, source):
    result = []
    for token in YAML_PATH.findall(code):
        token = token.replace('${SCRIPT_DIR}/', '').replace('$SCRIPT_DIR/', '')
        choices = (Path(token), Path(path).parent / token)
        for choice in choices:
            if not choice.is_absolute() and (source / choice).is_file():
                result.append(choice.as_posix())
                break
    return unique(result)


def entry_facts(path, raw, configs):
    entry = active_code(path, raw)
    code = '\n'.join((entry, *(active_code(p, raw) for p, raw in configs.items())))
    facts = {}
    for key, quoted, double, bare in re.findall(r"""--([\w-]+)(?:\s+|=)(?:'([^'\n]*)'|"([^"\n]*)"|([^\s\\]+))""", code):
        key = key.replace('-', '_')
        value = quoted or double or bare
        if OPTION.fullmatch(key) and not value.startswith(('--', '$(')):
            facts.setdefault(key, []).append(value)
    for key, value in re.findall(r'^\s*(\w+):[ \t]+([^\n#]+)', '\n'.join(configs.values()), re.M):
        if OPTION.fullmatch(key):
            facts.setdefault(key, []).append(value.strip().strip("'\042"))
    for key, value, py_key, py_value in ENV.findall(code):
        facts.setdefault(key or py_key, []).append((value or py_value).strip("'\042"))
    for key in list(facts):
        if key in ('model', 'teacher_model', 'reward_model', 'ref_model'):
            for value in facts[key][:]:
                if value.startswith('$'):
                    var = value.strip('${}')
                    for match in re.findall(rf"""(?m)^\s*(?:export\s+)?{re.escape(var)}=['"]?([^'"\s]+)""", code):
                        facts[key].append(match)
    if not path.endswith('.sh'):
        python_lines = '\n'.join(line for line in code.splitlines()
                                 if not re.search(r'dataset|load_dataset', line, re.I))
        for value in MODEL.findall(URL.sub('', python_lines)):
            if not re.search(r'#|self-cognition|test_|^AI-ModelScope/|^swift/', value):
                facts.setdefault('model_literal', []).append(value)
        for value in re.findall(r"""from_pretrained\(\s*['"]([^'"\n]+)['"]""", python_lines):
            facts.setdefault('model', []).append(value)
    launches = unique(LAUNCH.findall(code))
    return entry, launches, {key: unique(values) for key, values in facts.items()}


def classify(path, entry, launches, facts):
    if path.startswith('examples/ascend/') or re.search(r'\b(ASCEND_RT_VISIBLE_DEVICES|torch_npu|HIP_VISIBLE_DEVICES)\b', entry):
        return 'other_device'
    if not entry.strip() and path.endswith('.sh'):
        return 'retired'
    if path in ('examples/export/ollama.sh', 'examples/export/push_to_hub.sh') or (
        facts.get('device_map') == ['cpu'] and facts.get('quant_method') is None
    ):
        return 'host'
    if re.search(r'/(?:openai_client|swift_client|client(?:_generative)?)\.py$', path) or (
        not launches and 'base_url' in entry and 'InferClient' in entry
    ) or path.startswith('examples/eval/eval_url/'):
        return 'client'
    has_asset = any(k.endswith('model') or k in ('model_literal', 'adapters') for k in facts)
    if '_plugin.py' in path or '/prepare_data.py' in path or '/my_register.py' in path:
        return 'helper'
    if not launches and not has_asset:
        if path.endswith('.py') and re.search(r'\b(?:cuda|from_pretrained|\.infer\()', entry):
            return 'assets'
        return 'helper' if path.endswith('.py') else 'assets'
    model_keys = ('model', 'teacher_model', 'ref_model', 'reward_model', 'model_literal')
    models = [value for key in model_keys for value in facts.get(key, []) if not value.startswith('$')]
    if not has_asset or not models or all(value.startswith(('$', '/', 'output/', 'megatron_output/', 'checkpoint')) for value in models):
        return 'assets'
    sizes = [float(n) for value in models for n in re.findall(r'(?<![\d.])(\d+(?:\.\d+)?)\s*[bB](?=[^a-zA-Z]|$)', value)]
    training = any(any(name.endswith(' ' + cmd) for cmd in ('sft', 'pt', 'rlhf')) for name in launches)
    heavy = (
        not sizes or max(sizes) > 8
        or any(k in facts for k in ('reward_model', 'teacher_model', 'ref_model', 'rlhf_type', 'quant_method'))
        or (training and (
            set(facts.get('tuner_type', ['full'])) - {'lora', 'adalora', 'adapter', 'boft', 'bone', 'reft', 'llamapro'}
            or any(w.startswith('megatron ') for w in launches)
        ))
        or any(float(n) >= 8192 for key in ('max_length', 'vllm_max_model_len') for n in facts.get(key, []) if n.isdigit())
        or any(x in entry for x in ('rollout', 'ZeRO', 'use_ray', 'sequence_parallel'))
    )
    return 'preflight' if heavy else 'candidate'


def capture(source, lock):
    revision = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all'], text=True)
    if revision != lock['commit'] or dirty:
        raise ValueError('Use a clean checkout at the pinned upstream revision')
    by_path = {}
    for paths in TASK_SOURCES.values():
        for path in paths:
            content = (source / path).read_bytes()
            raw = content.decode()
            entry = active_code(path, raw)
            refs = config_paths(path, entry, source)
            configs = {ref: (source / ref).read_text() for ref in refs}
            entry, launches, facts = entry_facts(path, raw, configs)
            by_path[path] = {
                'sha256': hashlib.sha256(content).hexdigest(),
                'config_sha256': {ref: hashlib.sha256((source / ref).read_bytes()).hexdigest() for ref in refs},
                'launches': launches,
                'facts': facts,
                'assessment': classify(path, entry, launches, facts),
            }
    return {'commit': revision, 'scripts': by_path}


def load(titles, lock):
    data = json.loads(AUDIT.read_text())
    if data['commit'] != lock['commit']:
        raise ValueError('CUDA audit must be refreshed against the pinned upstream revision')
    expected = [path for task in titles for path in TASK_SOURCES[task]]
    if len(set(expected)) != len(expected) or set(expected) != data['scripts'].keys():
        raise ValueError('CUDA audit must cover every example script exactly once')
    return data['scripts']


def preflight_note(facts, english):
    if 'quant_method' in facts or 'quant_bits' in facts:
        return ('校准、转换和重载分别检查峰值。输出的量化位宽无法代表校准时的底座显存。',
                'Measure calibration, conversion and reload separately. Output bit width does not size the base during calibration.')[english]
    if ('rlhf_type' in facts or 'teacher_model' in facts or 'vllm_mode' in facts
            or 'reward_model' in facts):
        return ('分别估算训练、参考或教师模型和 rollout。共卡时测训练与生成切换的峰值，分卡同时运行时合计卡数。',
                'Size training, reference or teacher models and rollout separately. Measure role-switch peaks when sharing devices or sum concurrent disjoint allocations.')[english]
    if 'full' in facts.get('tuner_type', []):
        return ('保留全参训练方式，预检优化器初始化、首步反向和保存，确认哪些状态实际分片或卸载。',
                'Keep full fine-tuning and probe optimizer initialization, backward and saving. Confirm which states are actually sharded or offloaded.')[english]
    return NOTES['preflight'][english]


def load_estimates(lock, records, limits):
    data = json.loads(ESTIMATES.read_text())
    if data['commit'] != lock['commit']:
        raise ValueError('RTX 4090 estimates do not match the pinned Swift revision')
    all_limits = {path: row for task in limits.values() for path, row in task.items()}
    expected = {path for path, row in records.items()
                if row['assessment'] == 'preflight'
                and (path not in all_limits or all_limits[path].get('preflight_estimate'))}
    if set(data['scripts']) != expected:
        raise ValueError('RTX 4090 estimates must cover the original preflight set')
    for path, row in data['scripts'].items():
        if row['sha256'] != records[path]['sha256'] or row['basis'] not in data['basis']:
            raise ValueError(f'Stale script estimate: {path}')
        status = row['status']
        cards = row['cards']
        if status in ('plan', 'adjust', 'watch'):
            if (not cards or len(cards) > 2 or cards != sorted(set(cards))
                    or any(type(n) is not int or not 1 <= n <= 8 for n in cards)):
                raise ValueError(f'Invalid 4090 plan: {path}')
        elif ((status in ('blocked', 'unknown') and cards is None)
              or (status == 'external' and cards == [0])):
            pass
        else:
            raise ValueError(f'Invalid 4090 assessment: {path}')
        if (status == 'blocked') != bool(all_limits.get(path, {}).get('preflight_estimate')):
            raise ValueError(f'Inconsistent resource limit: {path}')
    return data


def estimate_cards(row, english):
    cards = row['cards']
    if cards is None:
        if row['status'] == 'blocked':
            return 'Does not fit within eight with this recipe' if english else '按当前配方，八卡仍不足'
        return 'Undetermined' if english else '未定'
    if len(cards) == 1:
        return f'{cards[0]} ' + ('GPU' if cards[0] == 1 else 'GPUs') if english else f'{cards[0]} 卡'
    return f'{cards[0]}–{cards[1]} GPUs' if english else f'{cards[0]}–{cards[1]} 卡'


def render(titles, lock, limits, english):
    records = load(titles, lock)
    estimates = load_estimates(lock, records, limits)
    lang = int(english)

    def result(path, limit):
        if path in estimates['scripts']:
            return estimates['scripts'][path]['status']
        if not limit:
            return records[path]['assessment']
        if limit.get('pending'):
            return 'multi_node'
        return 'repartition' if limit.get('repartition') else 'blocked'

    counts = Counter(result(path, limits.get(task, {}).get(path))
                     for task in titles for path in TASK_SOURCES[task])
    base = lock['repository'] + '/blob/' + lock['commit'] + '/'
    lines = [
        '# ' + ('RTX 4090 audit by official script' if english else 'RTX 4090 逐脚本适配盘点'),
        '', '[中文](cuda-4090-audit.md) · [English](cuda-4090-audit.en.md)',
        '', '[Support matrix](support.en.md)' if english else '[返回支持表](support.md)',
        '',
        (f'**{len(titles)} tasks, {len(records)} scripts and notebooks.** '
         'Planning estimates for one allocation of up to eight RTX 4090 GPUs at the pinned Swift revision. '
         'Extracted flags and named configs provide clues for estimating resources. Omitted flags still use runtime defaults. '
         'An adaptation candidate still needs a CUDA smoke run and peak measurement.'
         if english else
         f'**{len(titles)} 个任务，{len(records)} 个脚本和 Notebook。** '
         '固定 Swift 版本，单任务最多 8 张 RTX 4090。逐项列出可提取的模型、命令参数和引用配置。'
         '脚本未写出的选项仍遵循运行时默认值。可尝试适配的脚本仍需 CUDA 冒烟和峰值实测。'),
        '',
        ('Rebuild the source inventory with `python tools/cuda_resource_audit.py --capture /path/to/pinned-ms-swift`, then regenerate the paired pages with `python tools/support_matrix.py --update`.'
         if english else '重建清单时，先用 `python tools/cuda_resource_audit.py --capture /path/to/pinned-ms-swift` 读取固定上游，然后运行 `python tools/support_matrix.py --update` 生成中英文页面。'),
        '',
        ('The 202 former preflight entries now include starting GPU counts and the assumptions or missing measurements. '
         'A range is a planning interval. Choose a valid TP/EP/PP/SP/DP combination inside it. '
         'For BF16, weights alone take about 1.86 GiB per billion parameters. '
         'For full Adam, use DeepSpeed ZeRO-3 model states of roughly 18 bytes per parameter plus layer gathers, '
         'or Megatron distributed optimizer states of roughly 6 + 12/DP bytes per local model-parallel parameter. '
         'Then budget activations, evaluation, saving and co-resident models. '
         '[DeepSpeed](https://deepspeed.readthedocs.io/en/latest/memory.html) · '
         '[Megatron Core](https://docs.nvidia.com/megatron/dist-optimizer) · '
         '[vLLM KV cache](https://docs.vllm.ai/en/stable/configuration/optimization/)'
         if english else
         '原 202 条显存预检项已补充起测卡数、前提或缺失数据。区间用来规划，实际卡数要符合 TP/EP/PP/SP/DP 的整除约束。'
         'BF16 权重每十亿参数约 1.86 GiB。全参 Adam 的 ZeRO-3 模型状态按约 18 字节/参数加层聚合估算。'
         'Megatron 默认 BF16 分布式优化器按模型并行分片内每参数约 6 + 12/DP 字节估算，另计激活、评估、保存及同时驻留的模型。'
         '[DeepSpeed](https://deepspeed.readthedocs.io/en/latest/memory.html) · '
         '[Megatron Core](https://docs.nvidia.com/megatron/dist-optimizer) · '
         '[vLLM KV 缓存](https://docs.vllm.ai/en/stable/configuration/optimization/)'),
        '', '| ' + ('Assessment | Scripts' if english else '适配判断 | 脚本数') + ' |', '|---|---:|',
    ]
    lines.extend(f'| {labels[lang]} | {counts[key]} |' for key, labels in LABELS.items() if counts[key])
    for task, title in titles.items():
        lines += ['', '## ' + title['en' if english else 'zh'], '',
                  '| ' + ('Script | Model and launch facts | Assessment' if english else '脚本 | 模型与启动参数 | 适配判断') + ' |',
                  '|---|---|---|']
        for path in TASK_SOURCES[task]:
            row = records[path]
            limits_for_task = limits.get(task, {})
            limit = limits_for_task.get(path)
            status = result(path, limit)
            estimate = estimates['scripts'].get(path)
            if estimate:
                note = estimates['basis'][estimate['basis']]['en' if english else 'zh']
                note = f"**{estimate_cards(estimate, english)}**. {note}"
            elif limit:
                note = limit['en' if english else 'zh']
            elif status == 'preflight':
                note = preflight_note(row['facts'], english)
            else:
                note = NOTES[status][lang]
            label = LABELS[status][lang]
            detail = ['`' + token.replace('|', '/').replace('`', '') + '`' for token in row['launches']]
            for key, values in row['facts'].items():
                if key in ('NODE_RANK',):
                    continue
                snippet = key + '=' + '/'.join(values)
                detail.append('`' + snippet.replace('|', '/').replace('`', '') + '`')
            detail += [f'[{Path(ref).name}]({base}{ref})' for ref in row['config_sha256']]
            name = path.removeprefix(task + '/') if path.startswith(task + '/') else path.removeprefix('examples/')
            facts = ', '.join(detail) or '—'
            lines.append(f'| [`{name}`]({base}{path}) | {facts} | **{label}**. {note} |')
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture', required=True, type=Path, metavar='UPSTREAM_CHECKOUT')
    args = parser.parse_args()
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    data = capture(args.capture, lock)
    lines = ['{', f'  "commit": "{data["commit"]}",', '  "scripts": {']
    rows = [f'    {json.dumps(path)}: {json.dumps(record, ensure_ascii=False)}'
            for path, record in data['scripts'].items()]
    AUDIT.write_text('\n'.join(lines) + '\n' + ',\n'.join(rows) + '\n  }\n}\n')
