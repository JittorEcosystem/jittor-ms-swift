"""Render the public bilingual support table from a strict presentation registry.

Raw run receipts and their machine identities are intentionally outside this source.
"""
import hashlib
import json
import re
from pathlib import Path
from public_unit_executions import load_records, batch_links, execution_lines
from public_representative_history import load_history, history_overview, workflow_lines
from public_task_details import load_details, field as detail_field

ROOT = Path(__file__).resolve().parents[1]
PRIOR_REVISION = 'c8517d65cdc47284eee86c89cbb06a353071625f'
BERT_TASK = 'examples/infer/demo_bert.py'
EMBEDDING_SERVICE_TASK = 'examples/deploy/embedding'
LMDEPLOY_TASK = 'examples/infer/lmdeploy'
LMDEPLOY_EVIDENCE = 'lmdeploy-official-cuda.md'
EMBEDDING_INFER_TASK = 'examples/infer/demo_embedding.py'
EMBEDDING_INFER_EVIDENCE = 'qwen3-demo-embedding-cuda.md'
QUANTIZE_TASK = 'examples/export/quantize'
MLLM_TASK = 'examples/infer/demo_mllm.py'
MLLM_EVIDENCE = 'demo-mllm-dual-cuda-208861'
VLLM_INFER_TASK = 'examples/infer/vllm'
AGENT_INFER_TASK = 'examples/infer/demo_agent.py'
AGENT_INFER_EVIDENCE = 'agent-demo-bf16-parity'
AGENT_TRAIN_TASK = 'examples/train/agent'
REFT_TASK = 'examples/train/tuners/reft'
AGENT_DEPLOY_TASK = 'examples/deploy/agent'
AGENT_DEPLOY_EVIDENCE = 'agent-deploy-214691.md'
THINK_MODEL_TASK = 'examples/train/think_model'
ACTIVATION_OFFLOAD_TASK = 'examples/ascend/activation_cpu_offload'
QWEN3_VL_TASK = 'examples/models/qwen3_vl'
QWEN3_VL_EVIDENCE = 'qwen3-vl-training-4090.md'
MINICPMV_TASK = 'examples/models/minicpmv'
MINICPMV_EVIDENCE = 'minicpmv-official-cuda'
QWEN3_TTS_TASK = 'examples/models/qwen3_tts'
QWEN3_TTS_EVIDENCE = 'qwen3-tts-official-cuda'
OVIS2_TASK = 'examples/models/ovis2'
OVIS2_EVIDENCE = 'ovis2-official-cuda'
DEEPSEEK_VL2_TASK = 'examples/models/deepseek_vl2'
DEEPSEEK_VL2_EVIDENCE = 'deepseek-vl2-official-cuda'
HUNYUAN_OCR_TASK = 'examples/models/hunyuan_ocr'
HUNYUAN_OCR_EVIDENCE = 'hunyuan-ocr-216655'
PADDLE_OCR_TASK = 'examples/models/paddle_ocr'
PADDLE_OCR_EVIDENCE = 'paddleocr-vl16-215899'
OCR_NOTEBOOK_TASK = 'examples/notebook/qwen2vl-ocr'
GROUNDING_NOTEBOOK_TASK = 'examples/notebook/qwen2_5-vl-grounding'
SELF_COGNITION_TASK = 'examples/notebook/qwen2_5-self-cognition'
SELF_COGNITION_EVIDENCE = '../support/evidence/self-cognition-qwen25-default-cuda.md'
BERT_SOURCE = 'https://github.com/modelscope/ms-swift/blob/88d727951203256baa564c643c651b6f8d90fd7e/examples/infer/demo_bert.py'
CUDA_FOLLOW_UP_DIAGNOSTICS = {
    AGENT_TRAIN_TASK: 'agent-training',
    'examples/infer/sglang': 'sglang-inference',
    'examples/train/plugins/tuner_phi4_mm.sh': 'phi4-plugins',
    MLLM_TASK: 'multimodal-inference',
    'examples/eval/vlm': 'vlm-evaluation',
    SELF_COGNITION_TASK: 'self-cognition',
}
BERT_EVIDENCE = 'https://github.com/JittorEcosystem/jittor-ms-swift/blob/0f4aa2ae82052a21ab981ef082721e28be71869c/docs/validation.md#examples-infer-demo-bert-py'
DEVICES = ('cuda', 'rocm', 'ascend')
ALL_DEVICES = ('cpu',) + DEVICES
NAMES = {'cpu':'CPU','cuda':'NVIDIA / CUDA','rocm':'AMD / ROCm','ascend':'Ascend'}
UNIT_SCENES = {
    'general': 'tests/general/test_data_preprocess.py',
    'infer': 'tests/infer/test_infer_engine_limits.py; tests/infer/test_transformers_engine.py',
    'llm': 'tests/llm/test_template.py; tests/llm/test_custom.py',
    'math_template': 'tests/test_align/test_template/test_llm.py',
    'megatron': 'tests/megatron/test_ray_gkd.py',
    'align': 'tests/test_align/test_rlhf_loss.py',
    'train': 'tests/train/test_pt.py; tests/train/test_rlsd_reweight.py; tests/train/test_sdar_loss.py; tests/train/test_sft.py; tests/train/test_vllm_importance_sampling_basic.py',
    'utils': 'tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py; tests/utils/test_torch_utils.py',
    'tuners': 'tests/tuners/test_swift_base.py',
    'cls_alignment': 'tests/test_align/test_cls.py',
}
UNIT_DEVICE_SCENES = {
    ('infer','cpu'): 'tests/infer/test_infer_engine_limits.py',
    ('infer','cuda'): 'tests/infer/test_transformers_engine.py',
    ('utils','cpu'): 'tests/utils/test_assemble_teacher_topk_logprobs.py; tests/utils/test_max_reserved_memory.py; tests/utils/test_torch_utils.py',
    ('utils','cuda'): 'tests/utils/test_multi_teacher.py; tests/utils/test_teacher_advantage.py; tests/utils/test_assemble_teacher_topk_logprobs.py',
}

# Links to results already public on main. Each entry is one selected official
# entrypoint, not a new run or a claim that every recipe under a directory passed.
PUBLISHED_OFFICIAL_CASES = {
    LMDEPLOY_TASK: [(f'{LMDEPLOY_TASK}/{script}', 'lmdeploy-official-cuda.en.md', section)
                    for script, section in (('batch_ddp.sh', 'batch-ddp'), ('mllm_tp.sh', 'mllm-tp'))],
    EMBEDDING_INFER_TASK: [(EMBEDDING_INFER_TASK, EMBEDDING_INFER_EVIDENCE)],
    MINICPMV_TASK: [(f'{MINICPMV_TASK}/train.sh', MINICPMV_EVIDENCE + '.en.md')],
    QWEN3_TTS_TASK: [(f'{QWEN3_TTS_TASK}/{script}', QWEN3_TTS_EVIDENCE + '.en.md', section)
                    for script, section in (('prepare_data.py', 'Audio encoding'),
                                            ('train.sh', 'Full fine-tuning'),
                                            ('infer.py', 'Checkpoint synthesis'))],
    OVIS2_TASK: [(f'{OVIS2_TASK}/train.sh', OVIS2_EVIDENCE + '.en.md')],
    DEEPSEEK_VL2_TASK: [(f'{DEEPSEEK_VL2_TASK}/train.sh', DEEPSEEK_VL2_EVIDENCE + '.en.md')],
    HUNYUAN_OCR_TASK: [(f'{HUNYUAN_OCR_TASK}/train.sh', HUNYUAN_OCR_EVIDENCE + '.en.md')],
    PADDLE_OCR_TASK: [(f'{PADDLE_OCR_TASK}/train.sh', PADDLE_OCR_EVIDENCE + '.en.md')],
    AGENT_DEPLOY_TASK: [
        (f'{AGENT_DEPLOY_TASK}/server.sh', AGENT_DEPLOY_EVIDENCE),
        (f'{AGENT_DEPLOY_TASK}/client.py', AGENT_DEPLOY_EVIDENCE),
    ],
    QWEN3_VL_TASK: [
        (f'{QWEN3_VL_TASK}/mixed.sh', QWEN3_VL_EVIDENCE, 'mixed'),
        (f'{QWEN3_VL_TASK}/zero3.sh', QWEN3_VL_EVIDENCE, 'zero3'),
    ],
    VLLM_INFER_TASK: [(f'{VLLM_INFER_TASK}/{script}.sh', 'official-vllm-cuda.md')
                      for script in ('mllm_tp', 'dp_tp', 'mllm_ddp')],
    THINK_MODEL_TASK: [
        (f"{THINK_MODEL_TASK}/{recipe}.sh", "think-model-cuda.md")
        for recipe in ("qwen3_demo1", "qwen3_demo2", "deepseek_r1")
    ],
    MLLM_TASK: [(MLLM_TASK, MLLM_EVIDENCE + '.md')],
    'examples/train/multimodal/rlhf/dpo': [('examples/train/multimodal/rlhf/dpo/lora.sh', 'multimodal-dpo-lora-205724-208492.md')],
    AGENT_TRAIN_TASK: [
        ('examples/train/agent/deepseek_r1.sh', 'agent-react-four-cuda.md'),
        ('examples/train/agent/loss_scale/train.sh', 'agent-hermes-lora-cuda.md'),
        ('examples/train/agent/loss_scale/infer_lora.py', 'agent-hermes-lora-cuda.md', 'Official LoRA inference / 官方 LoRA 推理'),
    ],
    'examples/train/plugins/loss_scale.sh': [('examples/train/plugins/loss_scale.sh', 'loss-scale-205134-205214.md')],
    'examples/train/plugins/tuner_phi4_mm.sh': [('examples/train/plugins/tuner_phi4_mm.sh', 'phi4-tuner-cuda13.md')],
    'examples/deploy/lora': [
        ('examples/deploy/lora/server.sh', 'lora-deploy-201829.md'),
        ('examples/deploy/lora/client.py', 'lora-deploy-201829.md'),
    ],
    'examples/train/multimodal/caption.sh': [('examples/train/multimodal/caption.sh', 'coco-caption-sft-200507-200716.md')],
    'examples/train/multimodal/grounding.sh': [('examples/train/multimodal/grounding.sh', 'coco-grounding-sft-201264-201650.md')],
    'examples/train/multimodal/audio.sh': [('examples/train/multimodal/audio.sh', 'aishell-audio-sft-200465-200735.md')],
    'examples/train/multimodal/ocr.sh': [('examples/train/multimodal/ocr.sh', 'latex-ocr-sft-200466-200714.md')],
    'examples/train/multimodal/video.sh': [('examples/train/multimodal/video.sh', 'videochatgpt-sft-200387-200715.md')],
    'examples/infer/demo_grounding.py': [('examples/infer/demo_grounding.py', 'grounding-animal-qwen25-vl-local.md')],
    'examples/infer/demo_reranker.py': [('examples/infer/demo_reranker.py', 'reranker-infer-qwen3-vl-local.md')],
    'examples/infer/transformers': [('examples/infer/transformers/bert.sh', 'transformers-bert-official-local.md')],
    'examples/deploy/bert': [
        ('examples/deploy/bert/server.sh', 'bert-deploy-local.md'),
        ('examples/deploy/bert/client.py', 'bert-deploy-local.md'),
    ],
    'examples/deploy/seq_cls': [
        ('examples/deploy/seq_cls/server.sh', 'seq-cls-official-qwen2-local.md'),
        ('examples/deploy/seq_cls/client.py', 'seq-cls-official-qwen2-local.md'),
    ],
    'examples/export/merge_lora.sh': [('examples/export/merge_lora.sh', 'merge-lora-simpo-cuda.md')],
    'examples/eval/llm': [
        ('examples/eval/llm/vllm.sh', 'eval-llm-gsm8k100-local.md'),
        ('examples/eval/llm/sglang.sh', 'eval-llm-gsm8k100-local.md'),
    ],
    'examples/export/quantize': [
        ('examples/export/quantize/bert/bnb.sh', 'quantize-bnb-bert-local.md'),
        ('examples/export/quantize/bert/gptq.sh', 'quantize-gptq-bert-local.md', 'cuDNN SDPA'),
        ('examples/export/quantize/bnb.sh', 'quantize-bnb-qwen25-local.md'),
        ('examples/export/quantize/fp8.sh', 'quantize-fp8-qwen25-local.md'),
        ('examples/export/quantize/gptq.sh', 'quantize-gptq-qwen25-local.md'),
        ('examples/export/quantize/gptq_v2.sh', 'quantize-gptqv2-qwen25-local.md'),
        ('examples/export/quantize/mllm/bnb.sh', 'quantize-bnb-qwen25vl-local.md'),
        ('examples/export/quantize/mllm/fp8.sh', 'quantize-fp8-qwen35-local.md'),
        ('examples/export/quantize/mllm/gptq.sh', 'quantize-gptq-qwen25vl-local.md', 'Decord'),
        ('examples/export/quantize/mllm/awq.sh', 'quantize-awq-qwen25vl-local.md', 'Decord, FP16'),
        ('examples/export/quantize/moe/bnb.sh', 'quantize-bnb-qwen3-moe-local.md', 'cuDNN SDPA, dequant-linear, expert sync'),
        ('examples/export/quantize/moe/fp8.sh', 'quantize-fp8-qwen3-moe-local.md', 'Dual RTX 4090, cuDNN SDPA, expert sync'),
        ('examples/export/quantize/omni/gptq.sh', 'quantize-gptq-qwen25omni-local.md', 'Dual RTX 4090 export, Decord, single-GPU reload'),
        ('examples/export/quantize/reward_model/bnb.sh', 'quantize-bnb-reward-local.md'),
        ('examples/export/quantize/reward_model/gptq.sh', 'quantize-gptq-reward-local.md'),
    ],
    'examples/infer/demo_bert.py': [('examples/infer/demo_bert.py', 'bert-infer-r14.md')],
    'examples/infer/demo_vllm_reasoning_parser.py': [('examples/infer/demo_vllm_reasoning_parser.py', 'qwen3-reasoning-parser-201834.md')],
    'examples/infer/sglang': [
        ('examples/infer/sglang/demo.sh', 'sglang-demo-201406.md'),
        ('examples/infer/sglang/tp.sh', 'sglang-tp-201477.md'),
    ],
    REFT_TASK: [
        (f'{REFT_TASK}/train.sh', 'reft-201194.md'),
        (f'{REFT_TASK}/train.sh', 'reft-resume-214806.md'),
        (f'{REFT_TASK}/train.sh', 'reft-qwen25-eager-200571.md'),
    ],
    'examples/eval/vlm': [
        ('examples/eval/vlm/eval.sh', 'realworldqa-vllm-piecewise-200504.md', 'vLLM PIECEWISE'),
        ('examples/eval/vlm/eval.sh', 'realworldqa-vllm-eager-200113.md', 'vLLM eager'),
    ],
    OCR_NOTEBOOK_TASK: [
        (f'{OCR_NOTEBOOK_TASK}/{name}', 'ocr-notebook-cuda.en.md')
        for name in ('ocr-sft.ipynb', 'infer.ipynb')
    ],
    SELF_COGNITION_TASK: [
        (f'{SELF_COGNITION_TASK}/{name}', SELF_COGNITION_EVIDENCE)
        for name in ('sft.sh', 'infer.sh', 'self-cognition-sft.ipynb', 'infer.ipynb')
    ],
    AGENT_INFER_TASK: [(AGENT_INFER_TASK, AGENT_INFER_EVIDENCE + '.en.md', 'infer')],
    'examples/deploy/reranker': [
        ('examples/deploy/reranker/server.sh', 'reranker-service-original-local.md', 'server.sh'),
        ('examples/deploy/reranker/client.py', 'reranker-service-original-local.md', 'client.py'),
        ('examples/deploy/reranker/client_generative.py', 'reranker-service-original-local.md', 'client_generative.py'),
    ],
}

ADAPTED_CUDA_CASES = {
    'examples/infer': (
        ('Two-row streamed dataset inference', '两条本地数据流式推理', 'public-swift-infer-dataset-188171-148.md'),
    ),
    'examples/deploy': (
        ('Public Transformers batch endpoint with two completions', 'Transformers 公开批量接口返回两条结果', 'public-swift-infer-batch-188171-82.md'),
    ),
    'examples/train/pretrain': (
        ('Eight FP16 optimizer attempts and checkpoint reload', '八次 FP16 优化尝试及检查点重载', 'public-swift-pretrain-188171-134.md'),
    ),
    'examples/train/rlhf/gkd': (
        ('One update each for full-vocabulary and top-k distillation', '全词表与 top-k 蒸馏各一次更新', 'public-swift-gkd-188171-121.md'),
    ),
    'examples/train/full/dft.sh': (
        ('Four BF16 optimizer updates on local Qwen2-0.5B', '本地 Qwen2-0.5B 的四步 BF16 更新', 'boft-dft-four-step-188171-74.md'),
    ),
}

def unit_scene(category, device):
    return UNIT_DEVICE_SCENES.get((category, device), UNIT_SCENES[category])
LABELS = {
    'tested': ('已验证','Verified'),
    'historical': ('历史通过','Historical pass'),
    'pending': ('待复验','Recheck pending'),
    'failed': ('回归失败','Regression failed'),
    'unverified': ('未验证','Unverified'),
    'partial': ('部分验证','Partially verified'),
    'bounded': ('限定验证','Bounded validation'),
}
VERIFIED_OFFICIAL_CUDA_WORKFLOWS = {
    HUNYUAN_OCR_TASK,
    DEEPSEEK_VL2_TASK,
    OVIS2_TASK,
    "examples/models/deepseek_ocr",

    MINICPMV_TASK,
    QWEN3_TTS_TASK,
    PADDLE_OCR_TASK,
    REFT_TASK,
    AGENT_DEPLOY_TASK,
    MLLM_TASK,
    'examples/train/plugins/loss_scale.sh',
    'examples/train/plugins/tuner_phi4_mm.sh',
    'examples/deploy/lora',
    'examples/app',
    'examples/sampler/sample',
    'examples/train/tuners/unsloth',
    'examples/train/multimodal/caption.sh',
    'examples/train/multimodal/grounding.sh',
    'examples/eval/eval_url',
    'examples/eval/vlm',
    'examples/infer/demo_vllm_reasoning_parser.py',
    'examples/train/multimodal/audio.sh',
    'examples/train/multimodal/video.sh',
    'examples/train/multimodal/ocr.sh',
}
REVIEWED_TESTED_CONFIGS = VERIFIED_OFFICIAL_CUDA_WORKFLOWS | {
    BERT_TASK,
    GROUNDING_NOTEBOOK_TASK,
    'examples/models/internvl3',
    OCR_NOTEBOOK_TASK,
    LMDEPLOY_TASK,
    EMBEDDING_INFER_TASK,
    EMBEDDING_SERVICE_TASK,
    AGENT_INFER_TASK,
    THINK_MODEL_TASK,
    ACTIVATION_OFFLOAD_TASK,
    'examples/export/merge_lora.sh',
    # The BERT service uses the pinned Swift example with a recorded task-local
    # Jittor/compat runtime; its device row states that narrower identity.
    'examples/deploy/bert',
    'examples/deploy/reranker',
    'examples/eval/train_eval',
    'examples/train/optimizer/muon.sh',
    'examples/train/optimizer/muonclip.sh',
    'examples/train/tuners/bone',
    'examples/train/tuners/lora-ga',
    'examples/train/tuners/olora',
    'examples/train/tuners/pissa',
    'examples/infer/demo_reranker.py',
    'examples/infer/demo_grounding.py',
    'examples/infer/sglang',
    'examples/deploy/seq_cls',
    'examples/eval/llm',
    SELF_COGNITION_TASK,
}

def anchor(value):
    return re.sub('[^a-z0-9]+','-',value.lower()).strip('-')

def inputs():
    registry=json.loads((ROOT/'support/public-task-summary.json').read_text())
    all_titles=json.loads((ROOT/'support/tasks.json').read_text())
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    from validation_report import make_tasks
    discovered=make_tasks(scope,lock,all_titles)
    titles={task['id']:task['title'] for task in discovered[1:]}
    if registry.get('schema_version')!=1 or set(registry['tasks'])!=set(titles):
        raise ValueError('Public task registry differs from official task order')
    if registry['unit_tests']['status']!='partial' or set(registry['unit_tests'])!={'status','categories','additional_host_l1','additional_cuda_l1','additional_cuda_l2','additional_cuda_l3','additional_cuda_l4'}:
        raise ValueError('Invalid official unit inventory')
    batches = load_records()['batches']
    existing_cuda = {
        outcome['nodeid']
        for batch in batches if batch['backend'] == 'jittor' and batch['device'] == 'cuda'
        for outcome in batch['node_outcomes'] if outcome['call'] == 'passed'
    }
    pinned_sources = set(json.loads((ROOT / 'upstream/snapshot/source-tree.json').read_text()))
    seen_host = set()
    for record in registry['unit_tests']['additional_host_l1']:
        node = record['nodeid']
        batch = 'run' in record
        step = record['run' if batch else 'step']
        fields = {'nodeid', 'evidence', 'run' if batch else 'step'}
        if not batch and 'native_junit_sha256' in record:
            fields.add('native_junit_sha256')
            if not re.fullmatch(r'[0-9a-f]{64}', record['native_junit_sha256']):
                raise ValueError('Invalid native JUnit digest: ' + node)
        if set(record) != fields:
            raise ValueError('Invalid host receipt')
        if (node in seen_host or node.split('::')[0] not in pinned_sources or
                not re.fullmatch(r'tests/[\w/]+[.]py::test_\w+', node) or
                not re.fullmatch(r'host-[a-f0-9]{12}' if batch else r'[0-9]+[.]0', step)):
            raise ValueError('Invalid or duplicate host node: ' + node)
        seen_host.add(node)
        stem = ('support/evidence/host-template-batch-1225' if batch else
                'support/evidence/host-unit-' + step.split('.')[0])
        if batch and record['evidence'] == 'support/evidence/host-batch-' + step[5:] + '.md':
            stem = record['evidence'].removesuffix('.md')
        for suffix in ('.md', '.en.md'):
            text = (ROOT / (stem + suffix)).read_text()
            if batch:
                section = text.partition('## ' + step + '\n')[2].split('\n## ')[0]
                if f'`{node}`' not in section or not re.search(r'JUnit SHA256 `' + step[5:] + r'[0-9a-f]{52}`', section):
                    raise ValueError('Mismatched host batch: ' + node)
            if 'native_junit_sha256' in record and f"| PyTorch junit.xml | `{record['native_junit_sha256']}` |" not in text:
                raise ValueError('Missing native JUnit evidence: ' + node)
            if record['evidence'] != stem + '.md' or node not in text or step not in text:
                raise ValueError('Host evidence mismatch: ' + node)
    for record in registry['unit_tests']['additional_cuda_l1']:
        if set(record) != {'nodeid', 'evidence'}:
            raise ValueError('Invalid supplemental CUDA unit record')
        nodeid = record['nodeid']
        source, separator, _ = nodeid.partition('::')
        if not separator or not source.startswith('tests/') or source not in pinned_sources or nodeid in existing_cuda:
            raise ValueError('Invalid or duplicate supplemental CUDA node: ' + nodeid)
        evidence = record['evidence'].split('#', 1)[0]
        if not evidence.startswith(('docs/', 'support/evidence/')) or not (ROOT / evidence).is_file():
            raise ValueError('Missing reviewed CUDA unit evidence: ' + evidence)
        existing_cuda.add(nodeid)
    seen_l2 = set()
    for record in registry['unit_tests']['additional_cuda_l2']:
        if set(record) != {'nodeid', 'evidence'}:
            raise ValueError('Invalid supplemental CUDA L2 record')
        nodeid = record['nodeid']
        source, separator, _ = nodeid.partition('::')
        if not separator or not source.startswith('tests/') or source not in pinned_sources or nodeid in seen_l2:
            raise ValueError('Invalid or duplicate supplemental CUDA L2 node: ' + nodeid)
        evidence = record['evidence'].split('#', 1)[0]
        if not evidence.startswith(('docs/', 'support/evidence/')) or not (ROOT / evidence).is_file():
            raise ValueError('Missing reviewed CUDA L2 evidence: ' + evidence)
        seen_l2.add(nodeid)
    seen_l3 = set()
    for record in registry['unit_tests']['additional_cuda_l3']:
        if set(record) != {'nodeid', 'evidence'}:
            raise ValueError('Invalid supplemental CUDA L3 record')
        nodeid = record['nodeid']
        if nodeid in seen_l3 or nodeid not in existing_cuda or nodeid not in seen_l2:
            raise ValueError('Duplicate CUDA L3 node or missing L1/L2 evidence: ' + nodeid)
        evidence = record['evidence']
        if (not evidence.startswith('support/evidence/') or not evidence.endswith('.md')
                or '..' in evidence.split('/')
                or not all((ROOT / (evidence[:-3] + suffix)).is_file() for suffix in ('.md', '.en.md'))):
            raise ValueError('Missing paired CUDA L3 evidence: ' + evidence)
        seen_l3.add(nodeid)
    seen_l4 = set()
    for record in registry['unit_tests']['additional_cuda_l4']:
        if set(record) != {'nodeid', 'evidence'}:
            raise ValueError('Invalid supplemental CUDA L4 record')
        nodeid = record['nodeid']
        if nodeid in seen_l4 or nodeid not in existing_cuda or nodeid not in seen_l2:
            raise ValueError('Duplicate CUDA L4 node or missing L1/L2 evidence: ' + nodeid)
        evidence = record['evidence']
        if (not evidence.startswith('support/evidence/') or not evidence.endswith('.md')
                or '..' in evidence.split('/')
                or not all((ROOT / (evidence[:-3] + suffix)).is_file() for suffix in ('.md', '.en.md', '.json'))):
            raise ValueError('Missing paired CUDA L4 evidence: ' + evidence)
        seen_l4.add(nodeid)
    for task,row in registry['tasks'].items():
        if set(row)!={'devices'} or not set(row['devices'])<=set(DEVICES):raise ValueError('Invalid public device row')
        for device,record in row['devices'].items():
            if set(record)!={'status','config_count','configurations','source_version'}:raise ValueError('Non-whitelisted public field')
            if record['status'] not in LABELS:raise ValueError('Invalid task status')
            if record['status']=='bounded' and (device!='cuda' or task!=BERT_TASK or record['config_count']!=1):
                raise ValueError('Unreviewed bounded task status')
            if record['status']=='partial' and (device!='cuda' or task not in ('examples/deploy/bert','examples/deploy/lora','examples/deploy/embedding','examples/deploy/reranker','examples/deploy/seq_cls','examples/sampler/sample','examples/sampler/distill','examples/app','examples/export/quantize','examples/infer/demo_reranker.py','examples/infer/demo_grounding.py','examples/custom','examples/infer/demo_agent.py','examples/infer/demo_embedding.py','examples/infer/transformers','examples/eval/eval_url','examples/train/tuners/reft','examples/train/multimodal/rlhf/dpo',AGENT_TRAIN_TASK,SELF_COGNITION_TASK,VLLM_INFER_TASK,QWEN3_VL_TASK,GROUNDING_NOTEBOOK_TASK)):
                raise ValueError('Unreviewed partial task status')
            count=record['config_count']
            counted_partial = (task == EMBEDDING_SERVICE_TASK and device == 'cuda'
                               and record['status'] == 'partial' and count == len(record['configurations']))
            if count is not None and (type(count) is not int or count < 1 or
                                      (record['status'] not in ('tested','historical','bounded') and not counted_partial)):
                raise ValueError('Unverified count')
            for config in record['configurations']:
                if not set(config)<= {'model','precision','backend'} or not config.get('model'):
                    raise ValueError('Non-whitelisted configuration')
                if config['model'] not in {'BERT','InternLM2 reward','Qwen2.5-0.5B-Instruct','Qwen2.5-1.5B','Qwen2.5-3B-Instruct','Qwen2-0.5B','Qwen2 sequence classifier','TinyLlama','synthetic tiny Llama','BAAI/bge-reranker-v2-m3','Qwen3-Reranker-0.6B','Qwen3-Reranker-4B','Qwen3-VL-Reranker-2B','Qwen3-8B','Qwen3-Embedding-0.6B','Qwen3-Embedding-4B','Qwen3-VL-Embedding-2B','InternVL2.5-1B','InternVL3-8B','Qwen2.5-VL-7B-Instruct','Qwen2.5-VL-3B-Instruct','Qwen2.5-7B-Instruct','Qwen2-Audio-7B-Instruct','Qwen2-VL-2B-Instruct','Qwen2-VL-7B-Instruct','Phi-4-multimodal-instruct','Qwen2.5-Omni-7B','PaddleOCR-VL-1.6','HunyuanOCR','DeepSeek-VL2 Tiny','MiniCPM-V-4.6','Ovis2.5-2B','DeepSeek-OCR','Qwen3-TTS-12Hz-1.7B-Base'}:
                    raise ValueError('Unknown public model family')
                if config.get('backend') not in (None,'vllm','sglang','transformers'):
                    raise ValueError('Unknown public backend')
                if config.get('precision') not in (None,'FP32','FP16','BF16','NF4'):
                    raise ValueError('Unknown public precision')
            if record['source_version'] not in ('pinned-swift','earlier-swift','prior-record'):
                raise ValueError('Unknown public source revision')
    tested={task for task,row in registry['tasks'].items()
            if row['devices'].get('cuda',{}).get('status')=='tested'}
    bert = registry['tasks'][BERT_TASK]['devices']['cuda']
    proof = (ROOT / 'docs/cuda-evidence/bert-infer-r14.md').read_text()
    if (bert['source_version'] != 'pinned-swift' or bert['config_count'] != 1
            or bert['configurations'] != [{'model': 'BERT'}]
            or lock['commit'] != 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
            or not all(v in proof for v in (BERT_SOURCE, lock['commit'], '192338.0',
                                            'bc2944b05d80d3bcf80ab151b05139d4941f2bffacce6c4e7d93f98ee9e8e4b3',
                                            '3969c15348cb363f47c0d1a19414d570cbc9d5b2',
                                            '928ab61b9cbf34a5fe5a49d0606b454a82306bffa7dfdddcc945d66dacbe12c8'))):
        raise ValueError('Review BERT classification source and r14 CUDA evidence')
    if tested != REVIEWED_TESTED_CONFIGS:
        raise ValueError('Tested configuration status differs from reviewed records')
    return registry,titles,lock

def unit_totals(unit):
    cats=unit['categories']
    if len({x['id'] for x in cats})!=len(cats):raise ValueError('Duplicate unit category')
    total={'cpu_host':sum(x['cpu_host'] for x in cats)}
    for level in ('L1','L2','L3','L4'):
        total[level]=sum(x['cuda'][level] for x in cats)
    total['L1'] += len(unit['additional_cuda_l1'])
    total['L2'] += len(unit['additional_cuda_l2'])
    total['L3'] += len(unit['additional_cuda_l3'])
    total['L4'] += len(unit['additional_cuda_l4'])
    return total


def status(record,english):
    if not record:return LABELS['unverified'][int(english)]
    text=LABELS[record['status']][int(english)]
    count=record['config_count']
    if count:
        text+=(' · '+str(count)+((' configuration' if count==1 else ' configurations') if record['status']=='tested' else (' config' if count==1 else ' configs')) if english else ' · '+str(count)+' 配置')
    return text

def task_url(key,lock):
    kind='blob' if key.endswith(('.py','.sh')) else 'tree'
    return lock['repository']+'/'+kind+'/'+lock['commit']+'/'+key

def quantization_coverage():
    inventory = json.loads((ROOT / 'upstream/snapshot/source-tree.json').read_text())
    official = {path for path in inventory if path.startswith(QUANTIZE_TASK + '/') and path.endswith('.sh')}
    published = {path for path, *_ in PUBLISHED_OFFICIAL_CASES[QUANTIZE_TASK]}
    if not published <= official:
        raise ValueError('Published quantization scripts differ from the pinned inventory')
    pending = sorted(path[len(QUANTIZE_TASK) + 1:] for path in official - published)
    return len(published), len(official), pending


def cuda_4090_limits(titles):
    from task_sources import TASK_SOURCES

    audited = json.loads((ROOT / 'support/cuda-4090-limits.json').read_text())
    owners = {path: task for task in titles for path in TASK_SOURCES.get(task, ())}
    missing = audited.keys() - owners.keys()
    if missing:
        raise ValueError(f'CUDA resource notes lack a public task: {sorted(missing)}')
    by_task = {}
    for path, row in audited.items():
        by_task.setdefault(owners[path], {})[path] = row
    return by_task


def cuda_4090_lines(key, rows, lock, english):
    language = 'en' if english else 'zh'
    lines = ['', '<a id="cuda-4090-' + anchor(key) + '"></a>', '',
             '### ' + ('RTX 4090 original configurations' if english else 'RTX 4090 原配置限制'), '',
             '| ' + ('Official script | RTX 4090 × ≤8 | Reason' if english else '官方脚本 | RTX 4090 × ≤8 | 原因') + ' |',
             '|---|---|---|']
    for path, row in rows.items():
        url = task_url(path, lock)
        if row.get('pending'):
            label = 'Multi-node allocation pending' if english else '多机资源待确认'
        elif row.get('repartition'):
            label = 'Original GPU layout needs adjustment' if english else '原并行配置需调整'
        elif row.get('time_budget'):
            label = 'Insufficient runtime budget' if english else '运行时长资源不足'
        else:
            label = 'Insufficient hardware' if english else '硬件资源不足'
        reason = row[language]
        lines.append(f'| [`{path}`]({url}) | {label} | {reason} |')
    return lines + ['']


def support(registry,titles,lock,english):
    suffix='.en' if english else ''
    history = load_history(registry, titles, lock)
    ref = registry['representative_history']
    total_pairs = sum(ref['workflow_pairs'].values())
    counts = ref['unit_nodes']
    label = (
        f'Historical coverage · CPU {counts["cpu"]} · Ascend {counts["ascend"]} · {total_pairs} workflow pairs'
        if english else
        f'历史覆盖 · CPU {counts["cpu"]} 项 · 昇腾 {counts["ascend"]} 项 · 配对场景 {total_pairs} 项'
    )
    history_link = f'[{label}](validation{suffix}.md#representative-history)'
    total=unit_totals(registry['unit_tests'])
    limits = cuda_4090_limits(titles)
    audit_link = '[RTX 4090 audit by script](cuda-4090-audit.en.md)' if english else '[RTX 4090 全量逐脚本盘点](cuda-4090-audit.md)'
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'','[中文](support.md) · [English](support.en.md)','',
           ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('Device cells show only a bounded status and deduplicated coverage. Click for configuration, evidence and exclusions.' if english else '设备格仅显示限定状态与去重覆盖数；点击查看配置、证据和未覆盖范围。'),'',
           ('CUDA acceptance v2 records workflow, task quality, training/resume, and performance separately. Acceptance follows fixed upstream examples and explicitly requested configurations; optional extensions do not block completion. Device cells and counts change only after task evidence review; see [testing rules](testing.en.md#cuda-acceptance-v2).' if english else 'CUDA 验收 v2 分别记录流程、任务质量、训练/恢复与性能。验收按固定上游原例及用户明确要求的配置，额外扩展不阻塞原例结项；设备格和计数仅在逐任务证据复核后更新。见[测试规则](testing.md#cuda-acceptance-v2)。'),'',
           ('RTX 4090 limits assume up to eight 24 GB cards per job. A script is marked when its model and recipe exceed the memory or runtime budget, or require an unavailable CUDA kernel. Layout notes flag scripts that need a different GPU split. Unmarked scripts still need runtime verification.'
            if english else 'RTX 4090 按每任务最多 8 张 24 GB 卡核算。标注超出显存或运行时长预算，或需要本机不具备的 CUDA 内核的脚本。原并行配置需调整的脚本单独列出。未标注的脚本仍需实跑验证。'),'',
           '['+('Validation records' if english else '验证记录')+'](validation'+suffix+'.md) · ['+('Testing and acceptance rules' if english else '测试与验收规则')+'](testing'+suffix+'.md) · '+audit_link+' · '+history_link,'' ,
           '| '+('Task' if english else '任务')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |','|---|---|---|---|']
    accepted = accepted_unit_totals(lock)
    coverage = f"{accepted['cuda']}/{accepted['collected']}"
    unit = f'CUDA fully accepted {coverage}' if english else f'CUDA 完整验收 {coverage} 项'
    levels = ' · '.join(f'{level} {total[level]}' for level in ('L1', 'L2', 'L3', 'L4'))
    levels = f'{levels} passed' if english else f'{levels} 通过'
    validation = 'validation' + suffix + '.md'
    host = accepted['cpu_host']
    host_label = f'CPU / host fully accepted: {host}' if english else f'CPU / 主机完整验收 {host} 项'
    summary_link = validation + '#fully-accepted-unit-tests'
    complete = accepted['cuda'] + host
    overall = (f"Fully accepted {complete}/{accepted['collected']} (all devices)" if english
               else f"完整验收合计 {complete}/{accepted['collected']} 项")
    cuda_cell = '<br>'.join(f'[{label}]({summary_link})' for label in (overall, host_label, unit, levels))
    host_cases = [r for r in registry['unit_tests']['additional_host_l1']
                  if r['nodeid'] not in {'tests/general/test_dataset.py::test_dataset_info',
                                         'tests/general/test_model.py::test_modelscope_hub'}]
    for row in host_cases[:1]:
        name = row['nodeid'].split('::')[-1]
        label = 'Host L1 passed' if english else '主机 L1 通过'
        cuda_cell += f'<br>[{label} · {len(host_cases)} '+('additional cases' if english else '项（另列）')+f']({validation}#host-{name})'
    snapshot_label = 'December 13 rerun status' if english else '12 月 13 日复测进度'
    cuda_cell += f'<br>[{snapshot_label}](validation-status-20261213{suffix}.md)'
    count = len(repaired_templates(lock))
    paired = len(repaired_l2_steps(lock))
    profile_label = (f'CUDA with fixes · {count} functional passes, including {paired} L2 pass{"" if paired == 1 else "es"} (separate)' if english
                     else f'CUDA 修复配置功能通过 {count} 项，其中 L2 通过 {paired} 项（单列）')
    cuda_cell += f'<br>[{profile_label}]({validation}#astra3-repaired-templates)'
    review_label = 'OCR model state and array checks, aligner loss differences' if english else 'OCR 模型状态、数组复核与对齐层训练损失差异'
    cuda_cell += f'<br>[{review_label}]({validation}#ocr-aligner-review)'
    audit_label = 'InternVL2.5 MPO image · state and logits review' if english else 'InternVL2.5 MPO 图像配置 · 模型状态与分数复核'
    cuda_cell += f'<br>[{audit_label}]({validation}#mpo-image-audit-279267)'
    vl_label = 'Qwen2-VL deployment with fixes · scoped CUDA L1, streaming scores differ' if english else 'Qwen2-VL 部署修复配置 · 限定 CUDA L1，流式分数有差异'
    cuda_cell += f'<br>[{vl_label}]({validation}#vl-deploy-314030)'
    streaming_label = 'Qwen2 streaming SFT · separate stages, first loss differs' if english else 'Qwen2 流式训练 · 分阶段记录，首批损失有差异'
    cuda_cell += f'<br>[{streaming_label}]({validation}#streaming-split-319156)'
    z2_native = 'ZeRO-2 GRPO · native 0.5B substitute' if english else 'ZeRO-2 GRPO · 原生 0.5B 替代'
    cuda_cell += f'<br>[{z2_native}]({validation}#grpo-zero2-native-328131)'
    vz_native = 'vLLM + ZeRO-2 GRPO · native 0.5B substitute' if english else 'vLLM + ZeRO-2 GRPO · 原生 0.5B 替代'
    cuda_cell += f'<br>[{vz_native}]({validation}#grpo-vzero-native-328167)'
    vl_native = 'Visual GRPO · modified native run only' if english else '多模态 GRPO · 仅原生修复配置'
    cuda_cell += f'<br>[{vl_native}]({validation}#grpo-vl-native-328120)'
    grpo_run = 'Minimal GRPO · adapters match, generations differ' if english else '最小 GRPO · 适配器一致，生成结果不同'
    cuda_cell += f'<br>[{grpo_run}]({validation}#grpo-minimal-327685)'
    vit_run = 'Vision LoRA · nonfinite evaluation loss' if english else '视觉 LoRA · 验证损失非有限'
    cuda_cell += f'<br>[{vit_run}]({validation}#freeze-lora-vit-327884)'
    q38_vision = 'Qwen3.8 vision · 0.8B substitute' if english else 'Qwen3.8 视觉模板 · 0.8B 替代'
    cuda_cell += f'<br>[{q38_vision}]({validation}#qwen38-vision-328692)'
    full_vit = 'Full ViT · first-step gradient norm differs' if english else '全量视觉训练 · 首步梯度范数有差异'
    cuda_cell += f'<br>[{full_vit}]({validation}#freeze-full-vit-328119)'
    sp_resume = 'Qwen2 · two-GPU resume · L1' if english else 'Qwen2 · 双卡断点续训 · L1'
    cuda_cell += f'<br>[{sp_resume}]({validation}#sequence-resume-328964)'
    kto_llm = 'Qwen2-7B KTO · L1 with adjusted KL pairing' if english else 'Qwen2-7B KTO · 调整 KL 配对后通过 L1'
    cuda_cell += f'<br>[{kto_llm}]({validation}#kto-llm-327545)'
    mllm_dpo = 'Qwen2-VL DPO · reload OOM, validation losses differ' if english else 'Qwen2-VL DPO · 重载显存不足，验证损失超差'
    cuda_cell += f'<br>[{mllm_dpo}]({validation}#dpo-mllm-327937)'
    kto_mllm = 'Qwen2-VL-7B KTO · L1 with the same KL fix on both backends' if english else 'Qwen2-VL-7B KTO · 两端采用相同 KL 配对修复，通过 L1'
    cuda_cell += f'<br>[{kto_mllm}]({validation}#kto-mllm-328009)'
    hf_dpo = 'HF DPO · L1 passed, gradients differ' if english else 'HF DPO · L1 通过，梯度有差异'
    cuda_cell += f'<br>[{hf_dpo}]({validation}#hf-dpo-327297)'
    pt_split = 'Qwen2-7B pretraining · both runs passed, gradients differ' if english else 'Qwen2-7B 预训练 · 双端运行通过，梯度有差异'
    cuda_cell += f'<br>[{pt_split}]({validation}#pt-split-303481)'
    janus_score = 'Janus-Pro-1B · score differences' if english else 'Janus-Pro-1B · 分数有差异'
    cuda_cell += f'<br>[{janus_score}]({validation}#janus-316591)'
    gemma_turns = 'Gemma 3 1B · state matched, L2 incomplete' if english else 'Gemma 3 1B · 状态一致，L2 未完成'
    cuda_cell += f'<br>[{gemma_turns}]({validation}#gemma3-306559)'
    prefix_label = 'Yi-VL, CodeGeeX4 and Valley · score differences, CodeGeeX4 CUDA 13 comparison' if english else 'Yi-VL、CodeGeeX4 和 Valley · 分数差异及 CodeGeeX4 CUDA 13 对照'
    cuda_cell += f'<br>[{prefix_label}]({validation}#prefix-scores-312319)'
    mx_label = 'GPT-OSS · score differences and offline compilation' if english else 'GPT-OSS · 分数差异与离线编译'
    cuda_cell += f'<br>[{mx_label}]({validation}#gpt-oss-check-313733)'
    qvl_lm = 'Qwen-VL · LMDeploy caption equality and score differences' if english else 'Qwen-VL · LMDeploy 图像描述相等及分数差异'
    cuda_cell += f'<br>[{qvl_lm}]({validation}#qvl-lmdeploy-311553)'
    valley_label = 'Valley image · matching replies, scores differ' if english else 'Valley 图像 · 回复一致，分数仍有差异'
    cuda_cell += f'<br>[{valley_label}]({validation}#valley-image-318087)'
    tele_label = 'TeleChat2 · adapted template passed, both FP16 comparisons failed L2' if english else 'TeleChat2 · 模板修复配置通过，两次 FP16 对照均未通过 L2'
    cuda_cell += f'<br>[{tele_label}]({validation}#telechat2-318125)'
    glm_label = 'ChatGLM4 · template tokens match, agent tool differs, L2 failed' if english else 'ChatGLM4 · 模板词元一致，工具选择有分歧，L2 未通过'
    cuda_cell += f'<br>[{glm_label}]({validation}#chatglm4-317620)'
    mimo_label = 'MiMo-7B · CUDA 13 scores matched on both turns' if english else 'MiMo-7B · CUDA 13 两轮分数一致'
    cuda_cell += f'<br>[{mimo_label}]({validation}#mimo-317410)'
    offload_label_314602 = 'MiniCPM-V 2.5 · adapted functional pass, L2 failed' if english else 'MiniCPM-V 2.5 · 修复配置功能通过，L2 超差'
    cuda_cell += f'<br>[{offload_label_314602}]({validation}#offload-314602)'
    candidate_label_314744 = 'Keye-VL-8B-Preview · functional checks passed, L2 failed' if english else 'Keye-VL-8B-Preview · 双端功能通过，L2 超差'
    cuda_cell += f'<br>[{candidate_label_314744}]({validation}#candidate-314744)'
    reward_label = 'Reward models · assertion failures' if english else '奖励模型 · 原始断言失败'
    cuda_cell += f'<br>[{reward_label}]({validation}#reward-contract-305037)'
    video_label_314742 = 'MiniCPM-o 2.6 · both video replies failed the assertion' if english else 'MiniCPM-o 2.6 · 双端视频回复均未通过断言'
    cuda_cell += f'<br>[{video_label_314742}]({validation}#minicpmo-video-314742)'
    candidate_label_314748 = 'MiniCPM-V 2.6 · adapted functional pass, L2 failed' if english else 'MiniCPM-V 2.6 · 限定功能通过，L2 未通过'
    cuda_cell += f'<br>[{candidate_label_314748}]({validation}#candidate-314748)'
    offload_label_315396 = 'GLM-4V-9B · adapted functional pass, scores differ' if english else 'GLM-4V-9B · 修复配置功能通过，分数有差异'
    cuda_cell += f'<br>[{offload_label_315396}]({validation}#offload-315396)'
    offload_label_315450 = 'Qwen2.5-Omni · adapted functional pass, scores differ' if english else 'Qwen2.5-Omni · 修复配置功能通过，分数有差异'
    cuda_cell += f'<br>[{offload_label_315450}]({validation}#offload-315450)'
    paddle_label = 'PaddleOCR-VL · official L1, 30 tokens match' if english else 'PaddleOCR-VL · 官方 L1，30 个词元一致'
    cuda_cell += f'<br>[{paddle_label}]({validation}#paddle-316020)'
    offload_label_315681 = 'Qwen2-Audio · adapted functional pass, scores differ' if english else 'Qwen2-Audio · 修复配置功能通过，分数有差异'
    cuda_cell += f'<br>[{offload_label_315681}]({validation}#offload-315681)'
    offload_label_319377 = 'Kimi-VL-A3B-Instruct · adapted tokens match, L2 failed' if english else 'Kimi-VL-A3B-Instruct · 修复配置词元一致，L2 未通过'
    cuda_cell += f'<br>[{offload_label_319377}]({validation}#offload-319377)'
    glm41_label = 'GLM-4.1V · adapted functional pass, L2 failed' if english else 'GLM-4.1V · 修复配置功能通过，L2 未通过'
    cuda_cell += f'<br>[{glm41_label}]({validation}#offload-320740)'
    guard_label = 'Guard last-token L2 (2 repaired)' if english else 'Guard 末位 L2（修复配置 2 项）'
    cuda_cell += f'<br>[{guard_label}]({validation}#guard-logits)'
    sft_pair_label = 'SFT shared-weight logits' if english else 'SFT 共享权重末位对照'
    cuda_cell += f'<br>[{sft_pair_label}]({validation}#sft-paired-logits)'
    state_label = 'SFT checkpoint checks' if english else 'SFT 检查点核验'
    cuda_cell += f'<br>[{state_label}]({validation}#sft-state-readback)'
    gsm_label = 'GSM8K during training' if english else '训练中 GSM8K 逐题对照'
    cuda_cell += f'<br>[{gsm_label}]({validation}#gsm8k-paired)'
    gptq_label = 'GPTQ attention replay' if english else 'GPTQ 注意力回放'
    cuda_cell += f'<br>[{gptq_label}]({validation}#gptq-attention-replay)'
    dpo_label = 'DPO adapter comparison' if english else 'DPO 适配器对照'
    cuda_cell += f'<br>[{dpo_label}]({validation}#dpo-frozen)'
    prefix_label = 'Qwen2-7B prefix scores' if english else 'Qwen2-7B 前缀分数'
    cuda_cell += f'<br>[{prefix_label}]({validation}#qwen2-prefix-scores)'
    keye_label = 'Keye video · prefix passed, score L2 failed' if english else 'Keye 视频 · 前缀通过，分数 L2 未通过'
    gemma_audio_label = 'Gemma 3n audio scores' if english else 'Gemma 3n 音频得分'
    deploy_test_vllm_origin_label = 'Qwen2 direct vLLM server' if english else 'Qwen2 直接启动 vLLM'
    cuda_cell += f'<br>[{deploy_test_vllm_origin_label}]({validation}#qwen2-test-vllm-origin-306856)'
    deploy_test_vllm_label = 'Qwen2 Swift vLLM deployment' if english else 'Qwen2 Swift vLLM 部署'
    cuda_cell += f'<br>[{deploy_test_vllm_label}]({validation}#qwen2-test-vllm-306867)'
    glm41_image_label = 'GLM-4.1V image templates' if english else 'GLM-4.1V 图片模板'
    cuda_cell += f'<br>[{glm41_image_label}]({validation}#glm41-image-329914)'
    cuda_cell += f'<br>[{gemma_audio_label}]({validation}#gemma3n-audio-scores)'
    cuda_cell += f'<br>[{keye_label}]({validation}#keye-video-scores)'
    merge_label = 'LoRA merge training' if english else 'LoRA 合并前训练'
    cuda_cell += f'<br>[{merge_label}]({validation}#merge-training)'
    classification_label = 'Classifier adapters' if english else '分类适配器'
    cuda_cell += f'<br>[{classification_label}]({validation}#classification-adapters)'
    embedding_label = 'Embedding and ModernBERT inputs' if english else '向量模型与 ModernBERT 输入'
    cuda_cell += f'<br>[{embedding_label}]({validation}#embedding-inputs)'
    regression_label = 'Regression checkpoints' if english else '回归训练检查点'
    cuda_cell += f'<br>[{regression_label}]({validation}#regression-checkpoints)'
    archive_label = 'Reward model and GKD checkpoints' if english else '奖励模型与 GKD 检查点'
    cuda_cell += f'<br>[{archive_label}]({validation}#reward-gkd-checkpoints)'
    quant_label = 'AWQ and GPTQ adapter checks' if english else 'AWQ 和 GPTQ 适配器对照'
    cuda_cell += f'<br>[{quant_label}]({validation}#quantized-adapter-logits)'
    arc_label = 'ARC prediction comparison' if english else 'ARC 逐题对照'
    cuda_cell += f'<br>[{arc_label}]({validation}#arc-predictions)'
    qvl_label = 'Qwen-VL vision, language and generation checks' if english else 'Qwen-VL 视觉、语言首层与生成对照'
    cuda_cell += f'<br>[{qvl_label}]({validation}#qwen-vl-replay)'
    ds_label = 'DeepSeek-VL image request L2' if english else 'DeepSeek-VL 图像请求 L2'
    omni_label = 'Omni component and reduction checks' if english else 'Omni 组件与求和对照'
    cuda_cell += f'<br>[{omni_label}]({validation}#omni-text-component)'
    realworld_label = 'RealWorldQA pytest and per-item results' if english else 'RealWorldQA 原例与十题逐项核对'
    cuda_cell += f'<br>[{realworld_label}]({validation}#realworldqa-ten)'
    cuda_cell += f'<br>[{ds_label}]({validation}#deepseek-vl-response)'
    extra = 'GOT-OCR HF L1 and 12 vision layers' if english else 'GOT-OCR HF 补充 L1 与 12 层视觉对照'
    cuda_cell += f'<br>[{extra}]({validation}#got-ocr-supplement)'
    ovis_label = 'OvisOCR2 vision checks' if english else 'OvisOCR2 视觉对照'
    cuda_cell += f'<br>[{ovis_label}]({validation}#ovisocr2-vision)'
    historical_count = ref['unit_nodes']['ascend']
    old_runs = f'{historical_count} historical nodes' if english else f'历史验证 {historical_count} 项'
    task_label = 'Unit tests' if english else '单测'
    task_cell = f'[{task_label}](testing{suffix}.md)'
    lines.append('| ' + task_cell + ' | '
                 + cuda_cell + ' | [' + status(None,english) + '](' + validation + '#unit-tests) | ['
                 + status(None,english) + '](' + validation + '#unit-tests)'
                 + f'<br>[{old_runs}]({validation}#representative-history) |')
    for key,title in titles.items():
        cells=[]
        for dev in DEVICES:
            value=status(registry['tasks'][key]['devices'].get(dev),english)
            if key == QUANTIZE_TASK and dev == 'cuda' and registry['tasks'][key]['devices'].get(dev, {}).get('status') == 'partial':
                verified, total, _ = quantization_coverage()
                coverage = f'{verified}/{total}'
                value = f'Partially verified · {coverage} cases' if english else f'部分验证 · {coverage} 例'
            if key == THINK_MODEL_TASK and dev == 'cuda':
                value = 'Verified · 3/3 scripts' if english else '已验证 · 3/3 脚本'
            if key == QWEN3_VL_TASK and dev == 'cuda' and registry['tasks'][key]['devices'].get(dev, {}).get('status') == 'partial':
                value = 'Partially verified · 2/5 scripts' if english else '部分验证 · 2/5 脚本'
            if key == VLLM_INFER_TASK and dev == 'cuda':
                value = 'Partially verified · 3/4 scripts' if english else '部分验证 · 3/4 脚本'
            if key == AGENT_TRAIN_TASK and dev == 'cuda' and registry['tasks'][key]['devices'].get(dev, {}).get('status') == 'partial':
                verified = len({script for script, *_ in PUBLISHED_OFFICIAL_CASES[key]})
                value = f'Partially verified · {verified}/5 cases' if english else f'部分验证 · {verified}/5 例'
            target = anchor(key)
            if (key == 'examples/infer/demo_vllm_reasoning_parser.py' and dev == 'cuda'
                    and registry['tasks'][key]['devices'].get(dev, {}).get('status') == 'tested'):
                value = 'Verified · 1 single-GPU configuration' if english else '已验证 · 1 单卡配置'
                target = 'adaptation-execution-qwen3-reasoning-parser-201895'
            cell = '['+value+'](validation'+suffix+'.md#'+target+')'
            if key == QUANTIZE_TASK and dev == 'cuda':
                configs = 'BERT GPTQ (cuDNN SDPA) · Qwen2.5-3B FP8'
                prefix = 'Verified configurations' if english else '已验证配置'
                cell += f'<br>[{prefix} · {configs}]({validation}#quantization-entrypoint-evidence)'
            if dev == 'cuda' and key in limits:
                for kind in ('blocked', 'repartition', 'pending'):
                    paths = [
                        path for path, row in limits[key].items()
                        if (kind == 'blocked' and not row.get('pending') and not row.get('repartition'))
                        or (kind != 'blocked' and row.get(kind))
                    ]
                    if not paths:
                        continue
                    if kind == 'pending':
                        label = f'{len(paths)} multi-node pending' if english else f'{len(paths)} 个多机待确认'
                    elif kind == 'repartition':
                        label = f'{len(paths)} GPU layouts need adjustment' if english else f'{len(paths)} 个原并行配置需调整'
                    else:
                        label = f'{len(paths)} scripts exceed resources' if english else f'{len(paths)} 个脚本资源不足'
                    resource_link = f'validation{suffix}.md#cuda-4090-{anchor(key)}'
                    scripts = []
                    for path in paths:
                        name = path.removeprefix(key + '/') if path.startswith(key + '/') else path.removeprefix('examples/')
                        scripts.append(f'[`{name}`]({task_url(path, lock)})')
                    cell += f'<br>[{label}]({resource_link}) · ' + ', '.join(scripts)
            if dev == 'ascend' and key in history:
                count = sum(row['device'] == dev for row in history[key])
                if count:
                    label = (f'{count} historical ' + ('pair' if count == 1 else 'pairs')
                             if english else f'历史配对 {count} 项')
                    cell += f'<br>[{label}]({validation}#history-{anchor(key)})'
            cells.append(cell)
        task_cell='['+title['en' if english else 'zh']+']('+task_url(key,lock)+')'
        if key=='examples/export/ollama.sh':
            task_cell+=(' (Export does not require a GPU)' if english else '（导出不需要 GPU）')
        lines.append('| '+task_cell+' | '+' | '.join(cells)+' |')
    lines += ['', ('The linked [Ollama export case](validation.en.md#examples-export-ollama-sh) passed with the original CLI arguments on CPU/meta with zero program GPUs; its NVIDIA/CUDA cell remains unverified. Ollama create/run and GGUF conversion are separate workflows.' if english else '固定链接内的 [Ollama 导出 case](validation.md#examples-export-ollama-sh) 已按原始 CLI 参数在 CPU/meta 上生成 Modelfile，程序实际用卡 0；NVIDIA/CUDA 格仍为未验证。Ollama create/run 与 GGUF 转换属于独立流程。')]
    lines += ['', ('[Reward GPTQ bounded 8192 artifact: L1 and frozen 500-pair L2](validation.en.md#d-reward-gptq-fixed-500-20261208); private branch conditions, no duplicate count.' if english else '[Reward GPTQ 限定8192产物：L1 与冻结 500 对 L2](validation.md#d-reward-gptq-fixed-500-20261208)；限定私有分支，不重复计数。')]
    lines += ['', ('[D logprobs original CUDA functions](validation.en.md#d-logprobs-original-cuda-20261209): native/Jittor originals and candidate returned fields pass in the recorded configuration; no independent probability-parity credit.' if english else '[D 组 logprobs CUDA 原函数](validation.md#d-logprobs-original-cuda-20261209)：双端原函数与候选返回字段在限定配置通过，不计独立概率数值对齐。')]
    lines += ['', ('[D Qwen1.5 GPTQ original two-prompt L2](validation.en.md#d-qwen15-original-l2-20261211): both complete original prompt arrays match Native bitwise in the recorded private CUDA configuration.' if english else '[D 组 Qwen1.5 GPTQ 原两提示完整 L2](validation.md#d-qwen15-original-l2-20261211)：限定私有 CUDA 配置下原两提示完整数组均与 Native 逐位一致。')]
    lines += ['', ('[D MiniMind2 original frozen-prompt L2](validation.en.md#d-minimind2-original-l2-20261211): retained original L1 and bitwise native parity for all6400 logits in the recorded private CUDA configuration.' if english else '[D 组 MiniMind2 原冻结提示完整 L2](validation.md#d-minimind2-original-l2-20261211)：保留原 L1，限定私有 CUDA 配置下6400个logits与独立Native逐位一致。')]
    lines += ['', (
        '[D Reward original 32768 export and frozen 500-pair L2](validation.en.md#d-reward-original32768-frozen500-20261212): '
        'steps 257117.0/257117.1 pass on one RTX 4090; all 531 tensor payloads and the complete score file match Native bitwise. '
        'D has 20/20 applicable GPU nodes accepted under their recorded configurations.'
        if english else
        '[D 组 Reward 原32768完整导出与冻结500对L2](validation.md#d-reward-original32768-frozen500-20261212)：'
        '257117.0/257117.1单张RTX4090通过，531份张量载荷及完整评分文件逐位同Native；'
        'D组20/20适用GPU项均按各自记录配置验收。')]
    return '\n'.join(lines)+'\n'

def repaired_templates(lock):
    """Return distinct repaired-profile passes outside the pinned inventory."""
    inventory = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())
    seen = {node for group in inventory['groups'].values() for nodes in group.values() for node in nodes}
    rows = []
    for model, stem in [
            ('Janus-Pro-1B (interactive)', 'f-astra3-janus-profile-20261218'),
            ('Yi-VL-6B', 'f-astra3-yi-vl-profile-20261219'),
    ]:
        record = json.loads((ROOT / 'support/evidence' / (stem + '.json')).read_text())
        run = record['jittor']
        node = record['node_id']
        step = run.get('step_id', run.get('step'))
        fallback = record if 'fallback_after' in record else run
        if (node in seen or record['baseline_accepted'] is not False
                or record.get('upstream_commit', record.get('upstream_base')) != lock['commit']
                or run.get('allocated_gpu_count', record.get('gpus_per_step')) != 1
                or not re.fullmatch(r'\d+\.\d+', step or '')
                or fallback['fallback_before'] != 0 or fallback['fallback_after'] != 0):
            raise ValueError('Review repaired template evidence: ' + stem)
        rows.append((model, node.split('::')[-1], step, stem))
        seen.add(node)
    return rows


def verify_legacy_mpo_video(lock):
    stem = 'f-astra3-internvl25-mpo-video-profile-20261219'
    evidence = ROOT / 'support/evidence'
    old = json.loads((evidence / (stem + '.json')).read_text())
    step = old['jittor']['step']
    if not (old['baseline_accepted'] is False and old['upstream_commit'] == lock['commit']
            and old['jittor']['allocated_gpu_count'] == 1
            and old['jittor']['fallback_before'] == old['jittor']['fallback_after'] == 0):
        raise ValueError('Review the legacy MPO video profile')
    data = json.loads((evidence / 'mpo-video-l2-319947.json').read_text())
    native, jt, pair = data['native'], data['jittor'], data['comparison']
    identity = ('test_sha256', 'framework_source_commit', 'media_sha256', 'generated_ids_sha256', 'transformers')
    ok = (all(data[k] == old['jittor'][k] for k in identity)
          and data['node_id'] == old['node_id'] and data['model'] == old['model']
          and data['upstream_commit'] == lock['commit'] and data['baseline_accepted'] is False
          and step == '278951.0' and native['step'] == '306550.0' and jt['step'] == '319947.0'
          and native['step_exit'] == '1:0' and native['phase_complete'] is True
          and native['allocated_gpu_count'] == jt['allocated_gpu_count'] == 1
          and jt['step_exit'] == '0:0' and jt['original_assertion'] is True and jt['fallback'] == 0
          and jt['prefill_calls'] == 24 and jt['decode_calls'] == 1680
          and data['parameters_verified'] == 637 and data['assets_verified'] == 20
          and all(pair[k] is True for k in ('same_response', 'same_tokens', 'finite'))
          and pair['shape'] == [71, 151674] and pair['compared'] == 10768854
          and pair['atol'] == pair['rtol'] == 0.01 and pair['over'] == pair['different'] == pair['max_abs'] == 0
          and native['scores_sha256'] == jt['scores_sha256']
          == '53c594164d98a16c4db379694dc19d1faf0567ee4b2d675bd30f9b0effb22df0')
    if not ok:
        raise ValueError('Review video score evidence: ' + stem)


def verify_legacy_mpo_image(lock):
    stem = 'f-astra3-internvl25-mpo-image-profile-20261219'
    data = json.loads((ROOT / 'support/evidence' / (stem + '.json')).read_text())
    native, comparison = data['native'], data['comparison']
    candidate = data['jittor']
    step = candidate['step']
    audit = json.loads((ROOT / 'support/evidence/mpo-image-audit-279267.json').read_text())
    source = audit['source_review']
    ok = (audit['nodeid'] == data['node_id'] and audit['source_sha256'] == data['source_sha256']
          and audit['steps'] == [native['step'], data['jittor']['step']]
          and source['archived_test_sha256'] == data['source_sha256']
          and source['upstream_commit'] == data['upstream_commit']
          and source['checked_inputs_per_run'] == 25
          and source['native_step_script_archived_in_run'] is False
          and source['full_pinned_tree_verified'] is False
          and audit['baseline_accepted'] is False and audit['check'] == 'finite-and-hashed'
          and audit['arrays'] == {'buffer': [25, 800], 'input': [269, 4304021],
                                  'logits': [67, 10162158], 'vision': [1, 5248000]}
          and all(side['parameters'] == audit['parameters'] == 637
                  and side['model_fp32_sha256'] == audit['weights']
                  and side['hashes']['trace.jsonl'] == audit['trace']
                  and side['hashes']['loaded-checkpoint-value-verification.json'] == audit['inventory_sha256']
                  for side in (native, data['jittor']))
          and comparison['pass'] is True and not comparison['missing']
          and not comparison['extra'] and not comparison['failures']
          and sum(comparison['counts'].values()) == 362)
    if not (ok and data['upstream_commit'] == lock['commit'] and data['baseline_accepted'] is False
            and candidate['allocated_gpu_count'] == native['allocated_gpu_count'] == 1
            and candidate['fallback_before'] == candidate['fallback_after'] == 0
            and native['step'] == '274612.0' and step == '279267.0'):
        raise ValueError('Review the legacy MPO image profile')


def repaired_l2_steps(lock):
    """Only count numerical checks for configurations outside the pinned inventory."""
    verify_legacy_mpo_image(lock)
    steps = {}
    for _, _, step, stem in repaired_templates(lock):
        data = json.loads((ROOT / 'support/evidence' / (stem + '.json')).read_text())
        if data.get('full_model_L2_pass') is not True:
            continue
        native, comparison = data['native'], data['comparison']
        if not (comparison['pass'] is True and not comparison['errors']
                and comparison.get('hashes_equal', comparison.get('exact')) == comparison['count']
                and native['allocated_gpu_count'] == 1 and re.fullmatch(r'\d+\.\d+', native['step'])):
            raise ValueError('Review paired numerical evidence: ' + stem)
        steps[stem] = (native['step'], step)
    return steps


def loader_vision_pairs():
    return json.loads((ROOT / 'support/evidence/vision-loader-pairs-20261231.json').read_text())


def verify_loader_vision(lock, inventory):
    snapshot = ROOT / 'upstream/snapshot'
    digest = hashlib.sha256((snapshot / 'tests/test_align/test_template/test_vision.py').read_bytes()).hexdigest()
    for node, pair in loader_vision_pairs().items():
        page = json.loads((ROOT / pair['file']).read_text())
        n, j = page['native'], page['jittor']
        a, b = pair['runs']
        module = snapshot / 'source/swift' / pair['changed_file']
        if not (node == page['node_id'] == pair['node'] and node in inventory['groups']['F']['cuda']
                and page['upstream_commit'] == pair['pin'] == lock['commit']
                and n['swift_commit'] == pair['native_swift'] and j['swift_commit'] == pair['swift']
                and j['official_json_sha256'] == pair['official_sha256']
                and module.name in ('mllm.py', 'mplug.py', 'glm.py', 'qwen.py') and pair['applied'] != pair['pinned']
                and hashlib.sha256(module.read_bytes()).hexdigest() == pair['pinned']
                and pair['source'] == n['test_sha256'] == j['test_sha256'] == digest
                and n['manifest_sha256'] == a['asset_sha'] == b['asset_sha'] and n['media'] == j['media']
                and n['model_revision'] == a['revision'] == b['revision']
                and j['fallback_before'] == j['fallback_after'] == 0
                and a['raw'] == n['hashes']['raw.log'] and b['raw'] == j['raw_log_sha256']
                and a['junit'] == n['hashes']['junit.xml'] and b['junit'] == j['junit_xml_sha256']
                and pair['text_equal'] == (a['replies'] == b['replies'])
                and all(r['step'] == t['step'] and r['host'] == t['host'] and r['allocated_gpu_count'] == t['gpu_count'] == 1
                        for r, t in [(n, a), (j, b)])):
            raise ValueError('Check adapted vision loader ' + node)


def versioned_vision_pairs():
    return json.loads((ROOT / 'support/evidence/vision-version-pairs-20261231.json').read_text())


def verify_versioned_vision(lock, inventory):
    digest = hashlib.sha256((ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py').read_bytes()).hexdigest()
    for node, item in versioned_vision_pairs().items():
        evidence = json.loads((ROOT / item['file']).read_text())
        n, j = evidence['native'], evidence['jittor']
        a, b = item['runs']
        if not (node == evidence['node_id'] == item['node'] and node in inventory['groups']['F']['cuda']
                and item['source'] == n['test_sha256'] == j['test_sha256'] == digest
                and evidence['upstream_commit'] == lock['commit'] and item['model'] == evidence['model']
                and n['manifest_sha256'] == j['manifest_sha256'] and n['media'] == j['media']
                and n['model_revision'] == j['model_revision'] and a['version'] == b['version']
                and j['fallback_before'] == j['fallback_after'] == 0
                and all(run['step'] == row['step'] and run['host'] == row['host']
                        and run['allocated_gpu_count'] == row['gpus'] == 1 and run['transformers'] == row['version']
                        and run['hashes']['receipt.json'] == row['receipt'] and run['hashes']['junit.xml'] == row['junit']
                        and run['hashes']['raw.log'] == row['raw'] for run, row in [(n, a), (j, b)])):
            raise ValueError('Check vision version profile ' + node)
        if node.endswith('::test_gemma3n'):
            if b['step'] != '282962.0' or item['characters'] != 200 or a['reply'] == b['reply']:
                raise ValueError('Check Gemma3n instrumented prefix')
        elif a['reply'] != item['asserted'] or b['reply'] != item['asserted']:
            raise ValueError('Check full vision reply ' + node)


def vision_pairs():
    return json.loads((ROOT / 'support/evidence/vision-pairs-20261231.json').read_text())


def verify_vision_pairs(lock, inventory):
    path = 'tests/test_align/test_template/test_vision.py'
    digest = hashlib.sha256((ROOT / 'upstream/snapshot' / path).read_bytes()).hexdigest()
    pairs = vision_pairs()
    for node, pair in pairs.items():
        evidence = json.loads((ROOT / pair['file']).read_text())
        a, b = pair['runs']
        n, j = evidence['native'], evidence['jittor']
        if not (node.startswith(path + '::test_') and node in inventory['groups']['F']['cuda']
                and node == evidence['node_id'] == pair['node'] and pair['model'] == evidence['model']
                and pair['pin'] == evidence['upstream_commit'] == pair['candidate_commit'] == lock['commit']
                and pair['official_sha256'] == j['official_json_sha256']
                and pair['source'] == n['test_sha256'] == j['test_sha256'] == digest
                and j['fallback_before'] == j['fallback_after'] == 0
                and a['asset_sha'] == b['asset_sha'] == n['manifest_sha256']
                and a['files'] == b['files'] == n['files_verified']
                and a['revision'] == b['revision'] == n['model_revision']
                and a['media'] == b['media'] == [item[1] for item in n['media']]
                and n['media'] == j['media'] and a['media']
                and pair['text_equal'] == (a['replies'] == b['replies'])
                and all(r['step'] == run['step'] and r['host'] == run['host']
                        and r['gpu_count'] == run['allocated_gpu_count'] == 1
                        and len(r['replies']) == len(r['chars']) and min(r['chars']) > 0
                        and all(len(h) == 64 for h in r['replies']) for r, run in [(a, n), (b, j)])):
            raise ValueError('Check CUDA vision profile ' + node)
        for field, filename, name in [('raw', 'raw.log', 'raw_log'), ('junit', 'junit.xml', 'junit_xml'),
                                      ('receipt', 'receipt.json', 'receipt'), ('received', 'received.json', 'received')]:
            if a[field] != n['hashes'][filename] or b[field] != j[name + '_sha256']:
                raise ValueError('Check archived ' + field + ' for ' + node)


def verify_ovis_ocr2(lock, inventory):
    node = 'tests/test_align/test_template/test_vision.py::test_ovis_ocr2'
    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'f-astra3-ovisocr2-l2-profile-20261220.json').read_text())
    archive = json.loads((evidence / 'ocr-archive.json').read_text())[node]
    inputs = json.loads((evidence / 'ovisocr2-template-inputs-20261230.json').read_text())
    state, = [r for r in json.loads((evidence / 'ocr-load-315536.json').read_text()) if r['node'] == node]
    source = ROOT / 'upstream/snapshot' / node.partition('::')[0]
    pair, native, jt = data['comparison'], data['native'], data['jittor']
    replay = inputs['output_replay']
    if not (node in inventory['groups']['F']['cuda'] and data['node_id'] == inputs['node'] == node
            and hashlib.sha256(source.read_bytes()).hexdigest() == replay['test_sha256']
            and data['upstream_commit'] == state['upstream'] == lock['commit']
            and data['model'] == inputs['model'] == 'ATH-MaaS/OvisOCR2'
            and state['model_revision'] == inputs['revision'] and data['media_sha256'] == inputs['image_sha256']
            and inputs['historical_raw_log_sha256'] == [r['hashes']['raw.log'] for r in (native, jt)]
            and [native['step'], jt['step']] == archive['steps'] == inputs['historical_steps'] == ['280243.0', '280810.0']
            and native['allocated_gpu_count'] == jt['allocated_gpu_count'] == 1
            and jt['fallback_before'] == jt['fallback_after'] == state['candidate_fallback'] == 0
            and inputs['shared_result']['count'] == data['input_ids_count'] == 933
            and inputs['keyword_control']['version'] == 'v3'
            and replay['sides']['native'] == replay['sides']['candidate']
            and replay['sides']['native']['exact'] is True and replay['sides']['native']['hit'] == [226]
            and data['full_model_L2_pass'] is True and pair['pass'] is True and not pair['errors'] and not pair['missing']
            and data['atol'] == data['rtol'] == 0.01 and pair['exact'] == pair['count'] == archive['arrays'] == 250
            and archive['finite_equal'] == 79049728 and archive['logits'] == 56120320
            and archive == state['prior'] and state['parameter']['count'] == 473 and state['buffer']['count'] == 3
            and [r['step'] for r in state['runs']] == ['315538.0', '315538.1']
            and all(r['exit'] == '0:0' and r['gpu'] == '1 × RTX 4090' for r in state['runs'])):
        raise ValueError('Review OvisOCR2 profile evidence')


def verify_got_image(lock, inventory):
    node = 'tests/test_align/test_template/test_vision.py::test_got_ocr_hf'
    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'f-astra3-got-ocr-l2-profile-20261220.json').read_text())
    archive = json.loads((evidence / 'ocr-archive.json').read_text())[node]
    states = json.loads((evidence / 'ocr-load-315536.json').read_text())
    state, = [row for row in states if row['node'] == node]
    pair, native, jt = data['comparison'], data['native'], data['jittor']
    source = ROOT / 'upstream/snapshot' / node.partition('::')[0]
    if not (node in inventory['groups']['F']['cuda'] and data['node_id'] == node
            and hashlib.sha256(source.read_bytes()).hexdigest() == 'dc949a7c46b4ac9e276625fab8db818d92059a8839ae89feca733385a60682c0'
            and data['upstream_commit'] == state['upstream'] == lock['commit']
            and [native['step'], jt['step']] == archive['steps'] == ['279410.0', '280049.0']
            and native['allocated_gpu_count'] == jt['allocated_gpu_count'] == 1
            and jt['fallback_before'] == jt['fallback_after'] == state['candidate_fallback'] == 0
            and native['assets'] == jt['assets'] and len(jt['assets']) == 8
            and data['full_model_L2_pass'] is True and pair['pass'] is True and not pair['errors']
            and pair['atol'] == pair['rtol'] == 0.01 and pair['hashes_equal'] == pair['count'] == archive['arrays'] == 145
            and archive['finite_equal'] == 74150400 and archive['logits'] == 19438080
            and archive == state['prior'] and state['parameter']['count'] == 471 and state['buffer']['count'] == 2
            and [r['step'] for r in state['runs']] == ['315536.0', '315536.1']
            and all(r['exit'] == '0:0' and r['gpu'] == '1 × RTX 4090' for r in state['runs'])):
        raise ValueError('Review GOT-OCR HF CUDA evidence')


def verify_phi3_eager(lock, inventory):
    node = 'tests/test_align/test_template/test_vision.py::test_internvl2_phi3'
    evidence = ROOT / 'support/evidence'
    path = evidence / 'f-astra3-mini-internvl4b-phi3-profile-20261220.json'
    profile = json.loads(path.read_text())
    state = json.loads((evidence / 'phi3-buffers-315743.json').read_text())
    audit = json.loads((evidence / 'phi3-eager-v2-279445.json').read_text())
    source = ROOT / 'upstream/snapshot' / node.partition('::')[0]
    native, jt, control = (profile[k] for k in ('native', 'jittor', 'control'))
    pair = profile['comparison']
    ids = audit['input_and_output_id_sha256']
    if not (node in inventory['groups']['B']['cuda'] and profile['node_id'] == state['node'] == audit['node'] == node
            and profile['upstream_commit'] == audit['upstream_commit'] == lock['commit']
            and profile['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and audit['archived_swift_and_test_files'] == 533
            and audit['profile_sha256'] == state['prior_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
            and native['step'] == audit['native_phase_only'] == '269091.0' and native['job_state'] == 'FAILED'
            and native['native_pytest_exit'] == native['native_control_exit'] == 0
            and native['allocated_gpu_count'] == jt['allocated_gpu_count'] == control['allocated_gpu_count'] == 1
            and [audit['native_official'], jt['step'], control['step']] == ['253541.0', '279445.0', '279549.0']
            and set(ids) == {'253541.0', '269091.0', '279445.0', '279549.0'} and len(set(ids.values())) == 1
            and all(r['fallback_before'] == r['fallback_after'] == 0
                    and audit['runs'][r['step']]['xml'] == r['hashes']['numeric.xml']
                    and audit['runs'][r['step']]['log'] == r['hashes']['raw.log'] for r in (jt, control))
            and state['candidate_fallbacks'] == state['buffers'] == 0 and state['unmaterialized_at_load'] == 32
            and pair['parameters'] == state['parameters'] == 541 and pair['elements'] == state['values'] == 4146855936
            and pair['weight_digest_match'] is True and pair['prefixes_and_generated_ids_exact'] is True
            and pair['exact_fp32_score_arrays'] == 274 and audit['generated'] == [21, 104, 21, 128]
            and audit['finite_equal_scores'] == state['prior']['scores'] == 274 * 32020):
        raise ValueError('Review Phi-3 eager CUDA evidence')


def verify_r1_tool(lock, inventory):
    stem = 'a-r1-tool-profile-313336'
    step = '313336.0'
    evidence = ROOT / 'support/evidence'
    old = json.loads((evidence / (stem + '.json')).read_text())
    data = json.loads((evidence / 'r1-tool-l2-317722.json').read_text())
    pin = json.loads((ROOT / 'compatibility.json').read_text())
    native, jt, pair = data['native'], data['jittor'], data['comparison']
    identity = ('node_id', 'upstream_commit', 'test_sha256', 'profile', 'model', 'revision', 'transformers')
    ok = (all(data[k] == old[k] for k in identity)
          and data['node_id'] == pair['node'] == 'tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill'
          and data['upstream_commit'] == lock['commit']
          and data['sha256']['adapter.py'] == old['sha256']['adapter.py']
          and data['framework_source_commit'] == pin['framework_source_commit']
          and data['baseline_accepted'] is False and data['full_model_L2_pass'] is True
          and native == old['native'] and native['step'] == pair['native'] == '313335.0'
          and step == old['jittor']['step'] == '313336.0'
          and jt['step'] == pair['candidate'] == '317722.0'
          and native['allocated_gpu_count'] == jt['allocated_gpu_count'] == 1
          and native['exit'] == jt['exit'] == '0:0'
          and jt['flash']['hits'] == 1064 and jt['fallback'] == 0
          and data['finite'] is True and data['prompt_tokens'] == 105
          and all(pair[k] is True for k in ('complete', 'same_inputs', 'same_tokens', 'same_text'))
          and pair['state_entries'] == 340 and pair['state_diff'] == []
          and pair['matched_prefix'] == 38 and pair['compared'] == 5778432
          and pair['over'] == pair['max_abs'] == 0
          and pair['native_sha'] == pair['candidate_sha'] == native['score_sha256'])
    if not ok:
        raise ValueError('Review paired numerical evidence: ' + stem)
    run = old['jittor']
    source = ROOT / 'upstream/snapshot' / data['node_id'].partition('::')[0]
    if not (data['node_id'] in inventory['groups']['B']['cuda']
            and hashlib.sha256(source.read_bytes()).hexdigest() == data['test_sha256']
            and old['baseline_accepted'] is False and run['allocated_gpu_count'] == 1
            and run['exit'] == '0:0' and run['fallback_before'] == run['fallback_after'] == 0):
        raise ValueError('Review R1 tool pytest evidence')


def verify_qwen3_pinned(lock, inventory):
    node = 'tests/test_align/test_template/test_llm.py::test_qwen3'
    source = ROOT / 'upstream/snapshot' / node.partition('::')[0]
    pin = json.loads((ROOT / 'compatibility.json').read_text())
    record = json.loads((ROOT / 'support/evidence/cuda-unit-317143.json').read_text())
    if not (node in inventory['groups']['A']['cuda'] and record['nodeid'] == node
            and record['upstream_commit'] == lock['commit']
            and record['test_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and record['framework_source_commit'] == pin['framework_source_commit']
            and record['transformers'] == pin['recipe_versions']['transformers']
            and record['native_step'] == '257281.0' and record['candidate_step'] == '317143.0'
            and record['gpu_count_per_step'] == 1 and record['fallback'] == 0
            and record['original_assertions_passed'] is True
            and record['parameters_exact'] == 399 and record['buffer_count'] == 1
            and record['buffer_max_abs'] <= 1e-5 and record['matching_steps'] == [10, 67, 10, 67]
            and record['exact_finite_bf16_scores'] == 154 * 151936
            and record['L1'] is True and record['L2'] is True):
        raise ValueError('Review pinned Qwen3-4B evidence')


def verify_realworldqa(lock, inventory):
    evidence = ROOT / 'support/evidence'
    run = json.loads((evidence / 'realworldqa-pytest-324847.json').read_text())
    ref = (evidence / 'g-astra2-realworldqa-20261220.json').read_bytes()
    baseline = json.loads(ref)
    original = baseline['historical'][0]
    native = baseline['native_item_check']
    pytest_run = run['native_pytest']
    source = ROOT / 'upstream/snapshot/tests/eval/test_eval.py'
    expected = {'Qwen2_5-VL-3B-Instruct_RealWorldQA' + suffix for suffix in ('.xlsx', '_openai_result.xlsx')}
    if not (run['node'] == baseline['node_id'] == 'tests/eval/test_eval.py::test_eval_mllm'
            and run['node'] in inventory['groups']['G']['cuda']
            and baseline['upstream_base'] == lock['commit']
            and run['test_sha256'] == baseline['test_file_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and run['reference_sha256'] == hashlib.sha256(ref).hexdigest()
            and pytest_run['step'] == original['step'] == '250619.0'
            and pytest_run['errors'] == pytest_run['failures'] == pytest_run['skipped'] == 0
            and pytest_run['pytest_passed'] == run['pytest_passed'] == 1
            and run['native_step'] == native['step'] == '284026.0' and run['candidate_step'] == '324847.0'
            and pytest_run['gpu'] == run['gpu'] == native['device'] == 'NVIDIA GeForce RTX 4090'
            and pytest_run['gpu_count'] == run['gpu_count'] == native['allocated_gpus'] == 1
            and run['options'] == native['options'] == baseline['quality']['options']
            and run['loopback_timeout_seconds'] == 1200
            and run['service_shutdown_fallback'] == run['parent_fallback'] == 0
            and original['http_200_before_score'] == run['http_200_before_score'] == run['options']['eval_limit'] == 10
            and native['matched_scores'] == native['matched_predictions'] == 10
            and run['items'] == native['items']
            and [item['index'] for item in run['items']] == list(range(10))
            and sum(item['hit'] for item in run['items']) == run['correct']
            and native['overall'] == original['overall'] == run['correct'] / 10 == 0.7
            and set(run['workbooks']) == expected
            and all(book['native_sha256'] == native['artifact_sha256'][name]
                    and set(book['matching_xml_sha256']) == {'xl/worksheets/sheet1.xml', 'xl/sharedStrings.xml'}
                    for name, book in run['workbooks'].items())):
        raise ValueError('Check the ten-item RealWorldQA pytest and per-item evidence')


def verify_dataset_deployment(inventory):
    evidence = ROOT / 'support/evidence'
    record = json.loads((evidence / 'dataset-vllm-pairs-324807.json').read_text())
    source = ROOT / 'upstream/snapshot/tests/deploy/test_dataset.py'
    if (record['source_sha256'] != hashlib.sha256(source.read_bytes()).hexdigest()
            or record['dataset'] != 'AI-ModelScope/alpaca-gpt4-data-zh#1000'
            or record['request'] != {'seed': 42, 'max_tokens': 256, 'temperature': 0.8}
            or record['model'] != 'Qwen/Qwen2-7B-Instruct' or record['vllm'] != '0.29.0'
            or record['revision'] != '39693e977abe9d530648468641ad032a02ba93f7'
            or record['gpu_worker_sha256'] != 'f8ce441d277fd527fe6f5bb93677c8b14e9f74b1ca684b276e576f7516700545'):
        raise ValueError('Check the pinned vLLM dataset deployment inputs')
    expected = [('test_vllm', '306505.0', '306982.0'), ('test_vllm_origin', '306504.0', '324807.0')]
    for pair, (case, native_step, candidate_step) in zip(record['pairs'], expected, strict=True):
        native, candidate = pair['native'], pair['candidate']
        if not (pair['node'] == 'tests/deploy/test_dataset.py::' + case
                and pair['node'] in inventory['groups']['B']['cuda']
                and native['step'] == native_step and candidate['step'] == candidate_step
                and all(r['gpu_count'] == r['pytest_passed'] == 1
                        and r['printed_count'] == r['nonempty_choices'] == r['http_200'] == 1000
                        for r in (native, candidate))
                and candidate['parent_fallback'] == [0, 0] and candidate['first_worker_fallback'] == 0
                and candidate['strict_fallback_processes'] == 3 and candidate['worker_parameters'] == 7615616512):
            raise ValueError('Check vLLM batch responses and worker fallback evidence')


def verify_lmdeploy_dataset(lock, inventory):
    evidence = ROOT / 'support/evidence'
    data = json.loads((evidence / 'lmdeploy-responses-326475.json').read_text())
    reference = (evidence / 'lmdeploy-dataset-inputs-311470.json').read_bytes()
    control = json.loads(reference)
    source = ROOT / 'upstream/snapshot/tests/deploy/test_dataset.py'
    runs = data['runs']
    original = [runs[k] for k in ('311470.0', '318900.0')]
    probes = [runs[k] for k in ('326460.0', '326475.0')]
    if not (data['node'] == control['native_cuda']['node'] == 'tests/deploy/test_dataset.py::test_lmdeploy'
            and data['node'] in inventory['groups']['B']['cuda']
            and data['reference_sha256'] == hashlib.sha256(reference).hexdigest()
            and data['source'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and control['original_commit'] == lock['commit']
            and data['revision'] == control['revision'] and data['kv_fraction'] == 0.5
            and data['dataset'] == 'AI-ModelScope/alpaca-gpt4-data-zh#1000'
            and data['level'] == 'L1' and not data['quality_claim'] and not data['numerical_credit']
            and all(r['official'] and r['pytest_passed'] == 1 for r in original)
            and all(r['step'] == k and r['gpus'] == 1 and r['valid'] == r['printed'] == r['http200'] == 1000
                    and r['shutdown_complete'] for k, r in runs.items())
            and all(r['server_initial_fallback'] == 0 and r['parent_fallback'] == [0, 0]
                    for r in (original[1], probes[1]))
            and all(not r['official'] and r['usage'][0] == 154531 and sum(r['finish'].values()) == 1000
                    and r['length_limit_observation'] == {'requested': 256, 'reported': 257, 'count': 13}
                    for r in probes)
            and [r['finish']['empty_one_token_stop'] for r in probes] == [558, 556]
            and sum(data['comparison'].values()) == 1000):
        raise ValueError('Check LMDeploy batch receipts and reported length limits')


def verify_transformers_dataset(lock, inventory):
    evidence = ROOT / 'support/evidence'
    record = json.loads((evidence / 'cuda-unit-325739.json').read_text())
    reference = (evidence / 'transformers-dataset-318977.json').read_bytes()
    control = json.loads(reference)
    native, candidate = control['native_control'], record['candidate']
    source = ROOT / 'upstream/snapshot/tests/deploy/test_dataset.py'
    pair = record['comparison']
    counts = pair['counts']
    finish = record['candidate_finish']
    if not (record['node'] == native['node'] == candidate['node'] == 'tests/deploy/test_dataset.py::test_pt'
            and record['node'] in inventory['groups']['B']['cuda']
            and record['reference_sha256'] == hashlib.sha256(reference).hexdigest()
            and control['original_commit'] == lock['commit']
            and native['source'] == candidate['source'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and record['dataset'] == 'AI-ModelScope/alpaca-gpt4-data-zh#1000'
            and record['request'] == {'seed': 42, 'temperature': 0.8, 'max_tokens': 256}
            and native['step'] == record['native_step'] == '318977.0' and candidate['step'] == '325739.0'
            and all(r['state'] == 'COMPLETED' and r['gpus'] == r['pytest_passed'] == 1
                    and r['posts'] == r['valid'] == r['http200'] == 1000 for r in (native, candidate))
            and record['native_printed_count'] == candidate['printed_count'] == candidate['responses'] == 1000
            and candidate['parent_fallback'] == candidate['server_fallback_at_start_and_response_1000'] == [0, 0]
            and candidate['fallback'] == 0 and not pair['quality_claim']
            and pair['native_sha'] == native['evidence']['receipt.json']
            and pair['candidate_sha'] == candidate['evidence']['receipt.json']
            and sum(counts.values()) == sum(finish.values()) == 1000
            and counts['both_empty'] + counts['native_empty_only'] == native['empty']
            and counts['both_empty'] + counts['candidate_empty_only'] == candidate['empty']
            and candidate['empty'] == finish['empty_one_token_stop']):
        raise ValueError('Check the original Transformers dataset deployment and response receipts')


def verify_padding_mllm(lock, inventory):
    evidence = ROOT / 'support/evidence'
    run = json.loads((evidence / 'padding-mllm-325251.json').read_text())
    old = json.loads((evidence / 'padding-mllm-282726.json').read_text())
    source = ROOT / 'upstream/snapshot/tests/test_align/test_padding_side.py'
    rows = [mode['responses_sha256'] for mode in run['modes']]
    counts = [sum(a == b for a, b in zip(rows[i], rows[j], strict=True))
              for i, j in old['pairs_zero_based']]
    if not (run['node'] == old['nodeid'] in inventory['groups']['B']['cuda']
            and run['upstream_commit'] == lock['commit']
            and run['source_sha256'] == old['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
            and run['native_step'] == '282726.0' and old['native_pytest_passed']
            and run['step'] == '325251.0' and run['pytest_passed'] == 1
            and run['gpus'] == 1 and run['gpu'] == 'RTX 4090' and run['fallback'] == [0, 0]
            and run['model'] == old['model'] and run['batch_sizes'] == [1, 16, 1, 16]
            and len(rows) == 4 and all(len(row) == 20 for row in rows)
            and counts == run['comparison']['counts'] and run['native_equal'] == old['native_equal_responses']
            and run['eval_steps'] == [100, 124] and set(run['checkpoints']) == {'left', 'right'}
            and all(side['updates'][kind]['changed'] == side['updates'][kind]['tensors'] == 196
                    for side in run['checkpoints'].values() for kind in ('A', 'B'))):
        raise ValueError('Check Qwen2-VL padding pytest, adapters and response counts')


def accepted_unit_totals(lock):
    data = json.loads((ROOT / 'support/accepted-unit-nodes.json').read_text())
    host_node = 'tests/general/test_dataset.py::test_dataset_info'
    host_source = ROOT / 'upstream/snapshot/tests/general/test_dataset.py'
    if (host_node not in data['groups']['B']['cpu_host']
            or hashlib.sha256(host_source.read_bytes()).hexdigest()
            != '1ab67b752b2d9ceb4b2b6437b84db39c84271b3fd4113f7c7f717e66a1fa39cf'):
        raise ValueError('Review the host dataset loading receipts')
    hub_source = ROOT / 'upstream/snapshot/tests/general/test_model.py'
    if ('tests/general/test_model.py::test_modelscope_hub' not in data['groups']['B']['cpu_host']
            or hashlib.sha256(hub_source.read_bytes()).hexdigest()
            != '8d3554febad9553322f491b7d8243c6cb5773811bbb61f3d8b65a9b5eaf6a8b7'):
        raise ValueError('Review the host ModelScope processor receipts')
    verify_realworldqa(lock, data)
    verify_dataset_deployment(data)
    verify_lmdeploy_dataset(lock, data)
    verify_transformers_dataset(lock, data)
    verify_padding_mllm(lock, data)
    mpo = json.loads((ROOT / 'support/evidence/mpo-video-324100.json').read_text())
    video_source = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_video.py'
    if not (mpo['node'] == 'tests/test_align/test_template/test_video.py::test_internvl2_5_mpo'
            and mpo['node'] in data['groups']['F']['cuda'] and mpo['commit'] == lock['commit']
            and mpo['source_sha256'] == hashlib.sha256(video_source.read_bytes()).hexdigest()
            and mpo['steps'] == ['324080.0', '324100.0'] and mpo['fallback'] == [0, 0]
            and mpo['weights']['all_values_match'] and mpo['weights']['parameters'] == 637
            and mpo['transformers'] == '4.56.2' and mpo['gpu_count_per_step'] == 1):
        raise ValueError('Check the pinned InternVL2.5 MPO video pair')
    image_pair = json.loads((ROOT / 'support/evidence/mpo-image-326461.json').read_text())
    image_source = video_source.with_name('test_vision.py')
    native, candidate = image_pair['results']
    if not (image_pair['node'] == 'tests/test_align/test_template/test_vision.py::test_internvl2_5_mpo'
            and image_pair['node'] in data['groups']['B']['cuda'] and image_pair['commit'] == lock['commit']
            and image_pair['source_sha256'] == hashlib.sha256(image_source.read_bytes()).hexdigest()
            and (native['step'], candidate['step']) == ('323929.0', '326461.0')
            and native['weight'] == candidate['weight'] and native['trace'] == candidate['trace']
            and image_pair['parameters_matched'] == 637 and image_pair['arrays_compared'] == 362
            and image_pair['finite_arrays']['logits'] == [67, 10162158]
            and image_pair['mismatches'] == candidate['fallback'] == 0
            and image_pair['gpus_per_step'] == 1 and image_pair['full_response_assertions'] == 2
            and image_pair['pytest_each'] == dict(passed=1, failed=0, errors=0, skipped=0)):
        raise ValueError('Check the pinned InternVL2.5 MPO image pair')
    verify_legacy_mpo_video(lock)
    verify_qwen3_pinned(lock, data)
    evidence = ROOT / 'support/evidence'
    omni = json.loads((evidence / 'f-astra3-megrez-omni-profile-20261218.json').read_text())
    weather = json.loads((evidence / 'megrez-omni-277131.json').read_text())
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (omni['node_id'] == weather['node'] in data['groups']['F']['cuda']
            and omni['upstream_commit'] == lock['commit'] and len(weather['runs']) == 2
            and omni['jittor']['fallback_before'] == omni['jittor']['fallback_after'] == 0):
        raise ValueError('Check Megrez Omni template evidence')
    for name, step, rec in zip(('native', 'jittor'), ('276893.0', '277131.0'), weather['runs']):
        run = omni[name]
        logs = run['hashes'] if name == 'native' else {
            'raw.log': run['raw_log_sha256'], 'junit.xml': run['junit_xml_sha256'],
            'receipt.json': run['receipt_sha256'], 'received.json': run['received_sha256']}
        if not (run['step'] == rec['step'] == step and run['allocated_gpu_count'] == 1
                and run['test_sha256'] == rec['source'] == hashlib.sha256(pinned.read_bytes()).hexdigest()
                and run['swift_commit'] == rec['loader'] == omni['loader_commit']
                and rec['manifest'] == omni['native']['manifest_sha256'] and rec['files'] == 29
                and rec['media'] == run['media'] == omni['native']['media']
                and rec['audio'] == run['audio_sha256'] == omni['native']['audio_sha256']
                and all(rec['hashes'][k] == v for k, v in logs.items())
                and rec['chars'] == 99 and rec['weather'] == weather['weather_sha256']
                and rec['weather'] == 'd93816296635f8dd14a349a76b35287239ebbfc748b38bd628f60dd39a0d3161'):
            raise ValueError('Check Megrez Omni run ' + step)
    hun = json.loads((evidence / 'f-astra3-hunyuanocr-profile-20261218.json').read_text())
    review = json.loads((evidence / 'hunyuanocr-275444.json').read_text())
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (hun['node_id'] == review['node'] in data['groups']['F']['cuda']
            and hun['upstream_commit'] == lock['commit']
            and hun['jittor']['fallback_before'] == hun['jittor']['fallback_after'] == 0
            and len({h for item in review['sides'].values() for h in item['responses']}) == 1):
        raise ValueError('Check HunyuanOCR template evidence')
    for side, step in [('native', '275348.0'), ('jittor', '275444.0')]:
        run, record = hun[side], review['sides'][side]
        if not (run['step'] == record['step'] == step and run['allocated_gpu_count'] == 1
                and run['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest()
                and run['raw_log_sha256'] == record['log'] and run['junit_xml_sha256'] == record['xml']
                and record['pinned_swift_files'] == 532 and record['lengths'] == [266, 266]
                and len(record['responses']) == 2 and all(len(h) == 64 for h in record['responses'])):
            raise ValueError('Check HunyuanOCR run ' + step)
    evidence = ROOT / 'support/evidence'
    ui = json.loads((evidence / 'f-astra3-ui-tars-profile-20261218.json').read_text())
    review = json.loads((evidence / 'ui-tars-input-rotary-20261230.json').read_text())
    reply = review['archived_reply']
    runs = [ui['native'], ui['jittor']]
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (ui['node_id'] == review['node'] in data['groups']['F']['cuda']
            and ui['upstream_commit'] == lock['commit']
            and ui['jittor']['fallback_before'] == ui['jittor']['fallback_after'] == 0
            and review['historical_steps'] == [r['step'] for r in runs] == ['275432.0', '275619.0']
            and review['raw_sha256'] == [r['raw_log_sha256'] for r in runs]
            and all(r['allocated_gpu_count'] == 1 and r['test_sha256'] == review['test_sha256'] for r in runs)
            and hashlib.sha256(pinned.read_bytes()).hexdigest() == review['test_sha256']
            and reply['matched'] and reply['records'] == 4 and reply['tokens'] == 75
            and reply['action'] == 'click' and reply['point'] == [246, 113] and not reply['gui_executed']):
        raise ValueError('Check UI-TARS template evidence')
    video = json.loads((ROOT / 'support/evidence/qwen25-video-324056.json').read_text())
    path = 'tests/test_align/test_vllm_vlm.py'
    native, candidate = video['load_only']
    runs = video['official']
    if not (video['node'] == path + '::test_qwen2_5_vl_video' and video['node'] in data['groups']['B']['cuda']
            and hashlib.sha256((ROOT / 'upstream/snapshot' / path).read_bytes()).hexdigest() == video['source']
            and runs['307014.0']['native'] and not runs['312953.0']['native']
            and all(r['pytest'] and r['gpus'] == 1 and r['output'] == 64 for r in runs.values())
            and [native['step'], candidate['step']] == ['324037.0', '324056.0']
            and all(r['source_count'] == 824 and r['gpu_count'] == 1 and r['tied'] for r in video['load_only'])
            and native['source_digest'] == candidate['source_digest'] and candidate['fallback'] == 0
            and [native['targets'], candidate['targets']] == [644, 580]
            and video['language_cache']['unequal'] == 103 and not video['comparison']['all_scores']):
        raise ValueError('Check scoped Qwen2.5-VL video assertion and load records')
    evidence = ROOT / 'support/evidence'
    ocr = json.loads((evidence / 'f-astra3-deepseek-ocr-profile-20261219.json').read_text())
    native, candidate = ocr['native'], ocr['jittor']
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (ocr['node_id'] == 'tests/test_align/test_template/test_vision.py::test_deepseek_ocr'
            and ocr['node_id'] in data['groups']['F']['cuda']
            and ocr['upstream_commit'] == native['swift_commit'] == candidate['swift_commit'] == lock['commit']
            and candidate['fallback_before'] == candidate['fallback_after'] == 0
            and [native['step'], candidate['step']] == ['274299.0', '277991.0']
            and native['manifest_sha256'] == candidate['manifest_sha256'] and native['media'] == candidate['media']
            and native['model_revision'] == candidate['model_revision'] == '99e7e2063f5efd86e50e69c41d37f53b1438caad'
            and all(r['allocated_gpu_count'] == 1 and r['files_verified'] == 13
                    and r['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest() for r in (native, candidate))):
        raise ValueError('Check DeepSeek-OCR full text assertion')
    evidence = ROOT / 'support/evidence'
    ocr = json.loads((evidence / 'f-astra3-ovis2-ordered-rms-profile-20261219.json').read_text())
    received = json.loads((evidence / 'ovis2-received-278701.json').read_text())
    native, candidate = ocr['native'], ocr['jittor']
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (ocr['node_id'] == 'tests/test_align/test_template/test_vision.py::test_ovis2'
            and ocr['node_id'] in data['groups']['F']['cuda']
            and ocr['upstream_commit'] == native['swift_commit'] == candidate['swift_commit'] == lock['commit']
            and candidate['fallback_before'] == candidate['fallback_after'] == 0
            and [native['step'], candidate['step']] == ['278141.0', '278701.0']
            and native['manifest_sha256'] == received['sha'] and native['media'] == candidate['media']
            and native['model_revision'] == received['revision'] == '63d303670a24612b2d0dd368490fcd7f75989d73'
            and received['step'] == candidate['step'] and received['received_sha256'] == candidate['received_sha256']
            and candidate['ordered_rms'] and native['files_verified'] == received['files_verified'] == 14
            and all(r['allocated_gpu_count'] == 1
                    and r['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest() for r in (native, candidate))):
        raise ValueError('Check Ovis2 prefix assertion')
    evidence = ROOT / 'support/evidence'
    hun = json.loads((evidence / 'f-astra3-dots-ocr-profile-20261218.json').read_text())
    review = json.loads((evidence / 'dots-ocr-275802.json').read_text())
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (hun['node_id'] == review['node'] in data['groups']['F']['cuda']
            and hun['upstream_commit'] == lock['commit']
            and hun['jittor']['fallback_before'] == hun['jittor']['fallback_after'] == 0
            and hun['files_verified'] == 16 and hun['cross_backend_text_equal'] is False
            and hun['native']['image_sha256'] == hun['jittor']['image_sha256']
            and len({h for item in review['sides'].values() for h in item['responses']}) == 2):
        raise ValueError('Check dots.ocr template evidence')
    for side, step in [('native', '275359.0'), ('jittor', '275802.0')]:
        run, record = hun[side], review['sides'][side]
        if not (run['step'] == record['step'] == step and run['allocated_gpu_count'] == 1
                and run['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest()
                and run['raw_log_sha256'] == record['log'] and run['junit_xml_sha256'] == record['xml']
                and record['pinned_swift_files'] == 532 and len(set(record['responses'])) == 1
                and len(record['responses']) == 2 and all(len(h) == 64 for h in record['responses'])):
            raise ValueError('Check dots.ocr run ' + step)
    evidence = ROOT / 'support/evidence'
    ocr = json.loads((evidence / 'f-astra3-unlimited-ocr-profile-20261219.json').read_text())
    output = json.loads((evidence / 'unlimited-ocr-278000.json').read_text())
    native, candidate = ocr['native'], ocr['jittor']
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (ocr['node_id'] == 'tests/test_align/test_template/test_vision.py::test_unlimited_ocr'
            and output['node'] == ocr['node_id'] and output['non_box_text_matches'] and output['partial_sixth_box']
            and [r['raw'] for r in output['runs']] == [native['raw_log_sha256'], candidate['raw_log_sha256']]
            and ocr['node_id'] in data['groups']['F']['cuda']
            and ocr['upstream_commit'] == native['swift_commit'] == candidate['swift_commit'] == lock['commit']
            and candidate['fallback_before'] == candidate['fallback_after'] == 0
            and [native['step'], candidate['step']] == ['275395.0', '278000.0']
            and native['manifest_sha256'] == candidate['manifest_sha256'] and native['media'] == candidate['media']
            and native['model_revision'] == candidate['model_revision'] == 'cd0bb2cd523778810abb511e84013ca7823075db'
            and all(r['allocated_gpu_count'] == 1 and r['files_verified'] == 16
                    and r['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest() for r in (native, candidate))):
        raise ValueError('Check Unlimited-OCR print test')
    evidence = ROOT / 'support/evidence'
    ocr = json.loads((evidence / 'f-astra3-janus-pro-cu13-profile-20261219.json').read_text())
    received = json.loads((evidence / 'janus7-278399.json').read_text())
    native, candidate = ocr['native'], ocr['jittor']
    pinned = ROOT / 'upstream/snapshot/tests/test_align/test_template/test_vision.py'
    if not (ocr['node_id'] == 'tests/test_align/test_template/test_vision.py::test_deepseek_janus'
            and ocr['node_id'] in data['groups']['F']['cuda']
            and ocr['upstream_commit'] == candidate['swift_commit'] == lock['commit']
            and candidate['fallback_before'] == candidate['fallback_after'] == 0
            and [native['step'], candidate['step']] == ['278103.0', '278399.0']
            and native['manifest_sha256'] == received['manifest'] and native['media'] == candidate['media']
            and native['model_revision'] == received['revision'] == 'a04c1cea177b70158b2fac94a0c1cfe9bc399943'
            and native['vendor_commit'] == candidate['vendor_commit'] == '1daa72fa409002d40931bd7b36a9280362469ead'
            and native['files_verified'] == received['files'] == 14 and candidate['received_sha256'] == received['received']
            and native['cuda_sdpa'] == candidate['cuda_sdpa'] == 'math'
            and all(r['allocated_gpu_count'] == 1
                    and r['test_sha256'] == hashlib.sha256(pinned.read_bytes()).hexdigest() for r in (native, candidate))):
        raise ValueError('Check Janus-Pro-7B full text assertion')
    verify_loader_vision(lock, data)
    verify_versioned_vision(lock, data)
    verify_vision_pairs(lock, data)
    image = json.loads((ROOT / 'support/evidence/qwen25-image-313798.json').read_text())
    path = 'tests/test_align/test_vllm_vlm.py'
    native, candidate = image['runs']
    if not (image['node'] == path + '::test_qwen2_5_vl' and image['node'] in data['groups']['B']['cuda']
            and hashlib.sha256((ROOT / 'upstream/snapshot' / path).read_bytes()).hexdigest() == image['source']
            and [native['step'], candidate['step']] == ['306934.0', '313798.0'] and candidate['fallback'] == 0
            and all(r['gpu_count'] == 1 and r['parameters'] == 3754622976 for r in image['runs'])
            and len(image['files']) == 12 and image['caption_chars'] == 318
            and image['prompt'] == 26 and image['generated'] == 64):
        raise ValueError('Check Qwen2.5-VL image caption receipts')
    paired = json.loads((ROOT / 'support/evidence/deepseek-vllm-pairs-318896.json').read_text())
    for name, control, step in [('deepseek_vl_v2', '318896.0', '304709.0'), ('deepseek_ocr', '318831.0', '300951.0')]:
        node = 'tests/test_align/test_vllm_vlm.py::test_' + name
        result = paired[node]
        profile, review = result['profile'], result['review']
        page = (ROOT / ('support/evidence/cuda-unit-' + step[:-2] + '.md')).read_text()
        if not (profile['node'] == review['node'] == node and node in data['groups']['G']['cuda']
                and profile['step'] == review['compared'] == step and review['step'] == control
                and profile['source_sha256'] == hashlib.sha256((ROOT / 'upstream/snapshot' / node.split('::')[0]).read_bytes()).hexdigest()
                and result['gpus_per_step'] == 1 and result['fallback'] == 0 and not review['numerical_credit']
                and review['same_text'] == (name == 'deepseek_vl_v2')
                and all(result[side][f] in page for side in ('native', 'candidate') for f in ('junit.xml', 'receipt.json'))):
            raise ValueError('Check DeepSeek vLLM pair ' + node)
    qvl = json.loads((ROOT / 'support/evidence/qvl-numbered-324222.json').read_text())
    qvl_source = ROOT / 'upstream/snapshot/tests/test_align/test_lmdeploy_vlm.py'
    nr, jr, extra = qvl['runs']
    if not (qvl['nodeid'] == 'tests/test_align/test_lmdeploy_vlm.py::test_qwen_vl'
            and qvl['nodeid'] in data['groups']['G']['cuda'] and qvl['upstream_commit'] == lock['commit']
            and qvl['source_sha256'] == hashlib.sha256(qvl_source.read_bytes()).hexdigest()
            and [r['step'] for r in qvl['runs']] == ['311553.0', '311520.0', '324222.0']
            and [r['input_lengths'] for r in qvl['runs']] == [[285, 285], [280, 285], [285]]
            and all(r['gpu_count'] == 1 for r in qvl['runs']) and qvl['candidate_fallback'] == 0
            and nr['sha256']['junit.xml'] == '4d4265bf68a8074282e8d1a28d1ddd812a6a857db3ecdd91640d789e45081dba'
            and jr['sha256']['junit.xml'] == '8fc14d1ce5c62fab6f3e1082728b41002c5deed2328fbf208e6cda2031f04cff'
            and extra['role'] == 'numbered pipeline only' and 'junit.xml' not in extra['sha256']
            and extra['reply_sha256'] == jr['reply_sha256'] and qvl['candidate_pipeline_scores_equal_archived_swift']
            and not qvl['numerical_credit'] and not qvl['performance_credit']):
        raise ValueError('Check Qwen-VL LMDeploy template receipts')
    templates = json.loads((ROOT / 'support/evidence/vision-template-pairs-1231.json').read_text())
    test_path = 'tests/test_align/test_template/test_vision.py'
    source = hashlib.sha256((ROOT / 'upstream/snapshot' / test_path).read_bytes()).hexdigest()
    turns = json.loads((ROOT / 'support/evidence/qwen-vl-turns-295410.json').read_text())
    repair = json.loads((ROOT / 'support/evidence/qwen-vl-turn2-324833.json').read_text())
    original, old = turns['native'], turns['candidate']
    if not (repair['node'] == turns['node'] == test_path + '::test_qwen_vl'
            and repair['node'] in data['groups']['F']['cuda'] and repair['source_sha256'] == source
            and repair['native_step'] == original['step'] == '295410.0'
            and repair['prior_step'] == old['step'] == '299802.0' and old['slurm_exit'] == '1:0'
            and original['pytest_exit'] == old['pytest_exit'] == 0
            and original['inputs'] == old['inputs'] and original['answers'][0] == old['answers'][0]
            and repair['input_ids'] == original['inputs'][1]['digest']
            and repair['answer_sha256'] == original['answers'][1] != old['answers'][1]
            and repair['generation_sha256'] == original['outputs'][1]['digest']
            and repair['step'] == '324833.0' and repair['gpu_count'] == repair['index_hits'] == 1
            and repair['restored'] and repair['fallback'] == 0 and repair['slurm_exit'] == '0:0'
            and not (repair['official_rerun'] or repair['numerical_credit'] or repair['baseline_accepted'])):
        raise ValueError('Check the staged Qwen-VL-Chat second turn')
    for case, group, steps in [('internvl3_8b', 'B', ['249391.0', '277208.0']),
                               ('qwen3_vl', 'F', ['271505.0', '276128.0'])]:
        node = test_path + '::test_' + case
        pair = templates[node]
        evidence = json.loads((ROOT / pair['file']).read_text())
        n, j = evidence['native'], evidence['jittor']
        a, b = pair['runs']
        if group == 'B':
            logs = [n['sha256']['log'], j['sha256']['log']]
            junit = [n['sha256']['junit'], j['sha256']['junit']]
        else:
            logs = [n['hashes']['native-console.log'], j['raw_log_sha256']]
            junit = [n['hashes']['native-junit.xml'], j['junit_xml_sha256']]
        if not (node == evidence['node_id'] and node in data['groups'][group]['cuda']
                and source == pair['test_sha256'] and lock['commit'] == evidence['upstream_commit']
                and [a['step'], b['step']] == steps == [n['step'], j['step']]
                and [a['log'], b['log']] == logs and [a['xml'], b['xml']] == junit
                and pair['same_reply'] == (a['reply'] == b['reply']) == (group == 'B')
                and j['fallback_before'] == j['fallback_after'] == 0
                and n['allocated_gpu_count'] == j['allocated_gpu_count'] == a['gpu_count'] == b['gpu_count'] == 1):
            raise ValueError('Check paired template replies for ' + node)
    llama = json.loads((ROOT / 'support/evidence/llama32-pair-311527.json').read_text())
    path = 'tests/test_align/test_template/test_llm.py'
    if not (llama['node'] == path + '::test_llama' and llama['node'] in data['groups']['E']['cuda']
            and hashlib.sha256((ROOT / 'upstream/snapshot' / path).read_bytes()).hexdigest()
            == llama['source']['fixed_ff512877_file_sha256']
            and [r['step'] for r in llama['runs']] == ['253777.0', '311527.0']
            and all(r['gpu_count'] == 1 for r in llama['runs'])
            and llama['parent_fallbacks'] == llama['worker_fallbacks'] == llama['replay'] == 0
            and llama['parameters'] == 1235814400 and llama['worker_checks'] == 4
            and llama['candidate_matching_turns'] == 2 and not llama['cross_engine_scores_verified']):
        raise ValueError('Check Llama 3.2 template receipts')
    verify_ovis_ocr2(lock, data)
    verify_got_image(lock, data)
    verify_phi3_eager(lock, data)
    verify_r1_tool(lock, data)
    source = 'tests/test_align/test_template/test_llm.py'
    digest = hashlib.sha256((ROOT / 'upstream/snapshot' / source).read_bytes()).hexdigest()
    pair = json.loads((ROOT / 'support/evidence/mimo-native-324041.json').read_text())
    native, candidate = pair['runs']
    if not (pair['nodeid'] == source + '::test_mimo' and pair['nodeid'] in data['groups']['E']['cuda']
            and pair['source_sha256'] == digest and native['step'] == '324041.0' and candidate['step'] == '317410.0'
            and candidate['fallback'] == 0 and all(r['gpu_count'] == 1 and len(r['generated']) == 4
                                                   and len(r['sha256']['original-junit.xml']) == 64 for r in pair['runs'])):
        raise ValueError('Check mimo template acceptance')
    pair = json.loads((ROOT / 'support/evidence/chatglm4-native-324054.json').read_text())
    native, candidate = pair['runs']
    if not (pair['nodeid'] == source + '::test_chatglm4' and pair['nodeid'] in data['groups']['E']['cuda']
            and pair['source_sha256'] == digest and native['step'] == '324054.0' and candidate['step'] == '317820.0'
            and candidate['fallback'] == 0 and all(r['gpu_count'] == 1 and len(r['generated']) == 4
                                                   and len(r['sha256']['original-junit.xml']) == 64 for r in pair['runs'])):
        raise ValueError('Check chatglm4 template acceptance')
    pair = json.loads((ROOT / 'support/evidence/telechat2-native-324246.json').read_text())
    native, candidate = pair['runs']
    if not (pair['nodeid'] == source + '::test_telechat2' and pair['nodeid'] in data['groups']['E']['cuda']
            and pair['source_sha256'] == digest and native['step'] == '324246.0' and candidate['step'] == '318125.0'
            and candidate['fallback'] == 0 and all(r['gpu_count'] == 1 and r['generated'] == [9, 9] for r in pair['runs'])
            and native['sha256']['original-junit.xml'] == 'c349627879cd1020d4a4da0c8a7ca644d204d2e9b608fd0dd23a6e3345985ac6'
            and candidate['sha256']['junit.xml'] == '129668aefabece6fa326c0cc44b6fe0ffbf072405f3b854ab441d8964e8efc92'):
        raise ValueError('Check telechat2 template acceptance')
    pair = json.loads((ROOT / 'support/evidence/minicpm-native-324267.json').read_text())
    native, candidate = pair['runs']
    profile = json.loads((ROOT / 'support/evidence/e-astra3-minicpm4-profile-20261217.json').read_text())
    control = profile['paired_native_functional']
    if not (pair['nodeid'] == source + '::test_minicpm' and pair['nodeid'] in data['groups']['E']['cuda']
            and profile['baseline_accepted'] is False and profile['node_id'] == pair['nodeid']
            and control['template_sha256'] == profile['template_sha256'] == pair['template_sha256']
            and control['original_assertions'] == 'passed' and control['allocated_gpu_count'] == 1
            and profile['jittor']['fallback_before'] == profile['jittor']['fallback_after'] == 0
            and profile['jittor']['sha256']['junit.xml'] == candidate['sha256']['junit.xml']
            and pair['model_files'] == profile['verified_files'] == 13
            and pair['source_sha256'] == digest and native['step'] == '324267.0' and candidate['step'] == '274291.1'
            and candidate['fallback'] == 0 and all(r['gpu_count'] == 1 and r['calls'] == 4 for r in pair['runs'])
            and native['sha256']['original-junit.xml'] == '7d5519df5eba55af7892ed0115fc59641014c241906948a74416f4de6d9fea5d'
            and candidate['sha256']['junit.xml'] == '05b45fad207698d04ec90724bfde453c46fa56174e37dcdbe59647b24cb55678'):
        raise ValueError('Check minicpm template acceptance')
    pair = json.loads((ROOT / 'support/evidence/deepseek-r1-distill-327121.json').read_text())
    profile = json.loads((ROOT / 'support/evidence/e-astra3-deepseek-r1-profile-20261217.json').read_text())
    if not (pair['node'] == profile['node_id'] == source + '::test_deepseek_r1_distill'
            and pair['node'] in data['groups']['E']['cuda'] and profile['baseline_accepted'] is False
            and pair['source'] == profile['source_sha256'] == digest and pair['template'] == profile['template_sha256']
            and pair['model'] == profile['model'] == 'deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B'
            and profile['jittor']['step'] == '274291.0' and pair['gpu'] == 1
            and pair['native'] == '306558.0' and pair['native_job_state'] == 'FAILED'
            and pair['candidate'] == '327121.0' and pair['matched_state'] == 340
            and pair['steps'] == [27, 128, 27, 128] and pair['vocabulary'] == 151936
            and pair['total'] == sum(pair['steps']) * pair['vocabulary']
            and pair['atol'] == pair['rtol'] == 0.01 and pair['mismatches'] == pair['fallback'] == 0
            and pair['finite'] and pair['inputs_equal'] and pair['response_equal']
            and pair['native_phase_assertion'] and pair['candidate_phase_assertion']):
        raise ValueError('Check DeepSeek-R1-Distill-Qwen-1.5B paired scores')
    pair = json.loads((ROOT / 'support/evidence/internlm-replies-327087.json').read_text())
    profile = json.loads((ROOT / 'support/evidence/e-astra2-internlm-chat7b-profile-20261217.json').read_text())
    native, candidate = pair['captures']
    if not (pair['nodeid'] == profile['node_id'] == source + '::test_internlm'
            and pair['nodeid'] in data['groups']['E']['cuda'] and profile['baseline_accepted'] is False
            and profile['jittor']['source_sha256'] == digest and profile['native']['target_and_helper_ast_equal']
            and profile['fallback_before'] == profile['fallback_after'] == candidate['fallback'] == 0
            and [r['step'] for r in pair['original_pytest']] == ['253519.0', '274437.0']
            and [r['junit'] for r in pair['original_pytest']] == [profile[k]['junit_sha256'] for k in ('native', 'jittor')]
            and pair['supplemental_step'] == '327087.0' and pair['gpu_count'] == 1
            and [native['role'], candidate['role']] == ['native', 'candidate']
            and all(r['parameters'] == 7321948160 and r['dtype'].split('.')[-1] == 'float16'
                    and len(r['reply_chars']) == 2 and min(r['reply_chars']) > 0 for r in pair['captures'])):
        raise ValueError('Check InternLM two-turn template receipts')
    pair = json.loads((ROOT / 'support/evidence/internlm3-replies-326918.json').read_text())
    profile = json.loads((ROOT / 'support/evidence/e-astra2-internlm3-profile-20261217.json').read_text())
    native, candidate = pair['captures']
    if not (pair['nodeid'] == profile['node_id'] == source + '::test_internlm3'
            and pair['nodeid'] in data['groups']['E']['cuda'] and profile['baseline_accepted'] is False
            and profile['jittor']['source_sha256'] == digest and profile['native']['target_and_helper_ast_equal']
            and profile['fallback_before'] == profile['fallback_after'] == candidate['fallback'] == 0
            and [r['step'] for r in pair['original_pytest']] == ['253709.0', '274404.0']
            and [r['junit'] for r in pair['original_pytest']] == [profile[k]['junit_sha256'] for k in ('native', 'jittor')]
            and pair['supplemental_step'] == '326918.0' and pair['gpu_count'] == 1
            and pair['swift_jinja_second_reply_equal'] == [True, True]
            and [native['role'], candidate['role']] == ['native', 'candidate']
            and all(r['parameters'] == 8804241408 and r['dtype'] == 'torch.bfloat16'
                    and len(r['reply_chars']) == 4 and min(r['reply_chars']) > 0 for r in pair['captures'])):
        raise ValueError('Check InternLM3 repaired template receipts')
    code = json.loads((ROOT / 'support/evidence/codegeex4-312409.json').read_text())
    a, b = code['runs']
    if not (code['nodeid'] == source + '::test_codegeex4' and code['nodeid'] in data['groups']['E']['cuda']
            and code['source_sha256'] == digest and a['step'] == '312408.0' and b['step'] == '312409.0'
            and a['backend'] == 'native' and b['backend'] == 'jittor' and b['fallback'] == 0
            and all(r['gpu_count'] == 1 and len(r['tokens']) == 4 for r in (a, b))):
        raise ValueError('Check CodeGeeX4 template receipts')
    for name, stem, native_step, candidate_step in [
            ('test_gemma3', 'f-astra3-gemma3-llm-profile-20261219', '247822.0', '278070.0'),
            ('test_gpt_oss', 'a-gpt-oss-profile-313733', '313435.0', '313733.0')]:
        record = json.loads((ROOT / 'support/evidence' / (stem + '.json')).read_text())
        native, candidate = record['native'], record['jittor']
        if not (record['node_id'] == source + '::' + name and record['node_id'] in data['groups']['E']['cuda']
                and record['upstream_commit'] == lock['commit'] and record['baseline_accepted'] is False
                and native['step'] == native_step and candidate['step'] == candidate_step
                and candidate['fallback_before'] == candidate['fallback_after'] == 0
                and all(r['allocated_gpu_count'] == 1 and r.get('test_sha256', record.get('test_sha256')) == digest
                        for r in (native, candidate))):
            raise ValueError('Review CUDA template receipts: ' + stem)
    node = 'tests/test_align/test_template/test_vision.py::test_valley'
    previous = json.loads((ROOT / 'support/evidence/f-astra3-valley-image-profile-20261219.json').read_text())
    pairs = json.loads((ROOT / 'support/evidence/prefix-scores-312319.json').read_text())['pairs']
    valley, = [pair for pair in pairs if pair['node'] == node]
    if not (node in data['groups']['F']['cuda'] and previous['node_id'] == node
            and previous['upstream_commit'] == lock['commit']
            and valley['native']['step'] == '312834.0' and valley['candidate']['step'] == '312909.0'
            and valley['native']['gpus'] == valley['candidate']['gpus'] == 1
            and [r['matched_prefix_steps'] for r in valley['requests']] == [8, 7]
            and all(r['same_generated_tokens'] for r in valley['requests'])):
        raise ValueError('Review Valley image CUDA v2 receipts')
    if data['upstream_commit'] != lock['commit'] or set(data['collected']) != set(data['groups']):
        raise ValueError('Complete unit inventory differs from its upstream revision or groups')
    sources = set(json.loads((ROOT / 'upstream/snapshot/source-tree.json').read_text()))
    seen = set()
    totals = {'collected': sum(data['collected'].values()), 'cpu_host': 0, 'cuda': 0}
    for group, devices in data['groups'].items():
        if set(devices) != {'cpu_host', 'cuda'}:
            raise ValueError('Invalid complete unit device categories')
        for nodes in devices.values():
            for node in nodes:
                source, separator, _ = node.partition('::')
                if not separator or not source.startswith('tests/') or source not in sources or node in seen:
                    raise ValueError('Invalid or duplicate accepted unit node: ' + node)
                seen.add(node)
        cpu, cuda = len(devices['cpu_host']), len(devices['cuda'])
        count, collected = cpu + cuda, data['collected'][group]
        if count > collected:
            raise ValueError('Complete unit count exceeds the collected inventory')
        totals['cpu_host'] += cpu
        totals['cuda'] += cuda
    return totals


def accepted_unit_lines(lock, levels, english):
    accepted = accepted_unit_totals(lock)
    collected, host, cuda = (accepted[key] for key in ('collected', 'cpu_host', 'cuda'))
    values = [collected, host + cuda, cuda, host, *(levels[level] for level in ('L1', 'L2', 'L3', 'L4'))]
    lines = [
        '<a id="fully-accepted-unit-tests"></a>',
        '',
        '### ' + ('Official unit test progress' if english else '官方单测总进度'),
        '',
        ('| Collected tests | Fully accepted (all devices) | CUDA fully accepted | CPU / host fully accepted | CUDA L1 passed | CUDA L2 passed | CUDA L3 passed | CUDA L4 passed |'
         if english else '| 已收集总数 | 完整验收合计 | CUDA 完整验收 | CPU / 主机完整验收 | CUDA L1 通过 | CUDA L2 通过 | CUDA L3 通过 | CUDA L4 通过 |'),
        '|---:|---:|---:|---:|---:|---:|---:|---:|',
        '| ' + ' | '.join(map(str, values)) + ' |',
        '',
        ('The denominator is the number of collected pytest node IDs at the pinned upstream revision. Full acceptance requires all applicable levels for a node to pass. The CUDA level columns count reviewed evidence in selected public batches. These columns can overlap and should be read individually.'
         if english else '总数按固定上游版本已收集的 pytest 用例 ID 计。完整验收要求用例的所有适用等级通过。CUDA 各等级按已发布批次中复核的证据计，同一用例可出现在多个等级。'),
        '',
        '[' + ('Deduplicated accepted node IDs' if english else '去重后的已验收用例 ID')
        + '](../support/accepted-unit-nodes.json)',
        '',
        ('[Earlier ordered softmax profile](../support/evidence/mpo-video-l2-319947.en.md) · 306550.0 native phase and 319947.0 only.'
         if english else '[此前固定 softmax 归约顺序的配置](../support/evidence/mpo-video-l2-319947.md) · 仅限 306550.0 原生阶段和 319947.0。'),
        '',
        ('[InternVL2.5 MPO image](../support/evidence/mpo-image-326461.json) · PyTorch 323929.0 and Jittor 326461.0 each passed both full responses on one RTX 4090. Transformers 4.46.3 resolved the legacy model type through a process-local Swift alias from internvl2_5 to internvl_chat for this model only. The pinned test and template were unchanged. All 637 parameter tensors matched the checkpoint. All 362 finite arrays matched, including 67 steps of logits. Jittor recorded zero fallbacks. Inference only, with no performance claim. The earlier 279267.0 profile stays separate.'
         if english else '[InternVL2.5 MPO 图片](../support/evidence/mpo-image-326461.json) · PyTorch 323929.0 与 Jittor 326461.0 各用一张 RTX 4090，英文和中文回复均通过原始全文断言。两端采用 Transformers 4.46.3，仅在本模型的 Swift 加载进程中把旧类型名 internvl2_5 映射到 internvl_chat，固定版测试和模板保持不变。637 个参数张量均与检查点一致，362 个数组全部有限且一致，含 67 步分数。Jittor 零回退。本例只做推理，无性能声明。279267.0 的历史配置另列。'),
        '',
        ('[InternVL2.5 MPO video](../support/evidence/mpo-video-324100.json) · PyTorch 324080.0 and Jittor 324100.0 each passed the full response assertion on one RTX 4090 with Transformers 4.56.2. Both resolved the legacy model name to internvl_chat and kept the original template. The earlier ordered softmax score check remains specific to its configuration.'
         if english else '[InternVL2.5 MPO 视频](../support/evidence/mpo-video-324100.json) · 在 Transformers 4.56.2 下，PyTorch 324080.0 和 Jittor 324100.0 各用一张 RTX 4090，均通过完整回答断言。两端都将旧模型名解析为 internvl_chat，保留原模板。此前固定 softmax 归约顺序的分数结果仍仅适用于原限定配置。'),
        '',
        ('[December 13 rerun status](validation-status-20261213.en.md)'
         if english else '[12 月 13 日复测进度](validation-status-20261213.md)'),
        '',
    ]
    return lines


def reviewed_c_unit_sections():
    """Load the reviewed C pages without recasting mixed jobs as single-node runs."""
    data=json.loads((ROOT/'support/public-c-reviewed-sections.json').read_text())
    if data['schema_version'] != 1 or data['selected_cpu_host_count'] != 68:
        raise ValueError('Unexpected reviewed C unit inventory')
    anchors=data['reviewed_anchors']
    if len(anchors) != 8 or len(set(anchors)) != 8:
        raise ValueError('Unexpected reviewed C section anchors')
    selected=set(data['selected_cpu_host_node_ids'])
    if len(selected) != 68:
        raise ValueError('Duplicate reviewed C node')
    if data['split1_original_mixed_batch']['original_collected_count'] != 5 or data['split1_original_mixed_batch']['c_selected_count'] != 1:
        raise ValueError('Mixed split batch boundary changed')
    for language in ('zh','en'):
        record=data['languages'][language]
        body=record['sections_markdown']
        if len(record['table_rows']) != 6 or any(body.count('<a id="'+anchor+'"></a>') != 1 for anchor in anchors):
            raise ValueError('Reviewed C sections missing or duplicated')
        passed=body.split('<a id="unit-execution-c-bounded-peft-state-20261205"></a>',1)[0]
        body_nodes=re.findall(r'\[`(tests/[^`]+)`\]\(',passed)
        if len(body_nodes) != 68 or set(body_nodes) != selected:
            raise ValueError('Reviewed C exact nodes changed')
    return data


def reviewed_unit_notes():
    """Keep previously published unit notes when rebuilding both languages."""
    data=json.loads((ROOT/'support/public-unit-reviewed-notes.json').read_text())
    if data['schema_version'] != 1:
        raise ValueError('Unexpected reviewed unit note schema')
    for language in ('zh','en'):
        notes=data['languages'][language]['notes']
        if set(notes) != {'align','train','utils','llm','megatron','math_template','cls_alignment'} or any(not value.strip() for value in notes.values()):
            raise ValueError('Previously published unit notes missing')
    return data


def unit_lines(registry,lock,english):
    unit=registry['unit_tests'];total=unit_totals(unit)
    reviewed_c=reviewed_c_unit_sections()
    notes=reviewed_unit_notes()
    language='en' if english else 'zh'
    total['cpu_host']+=reviewed_c['selected_cpu_host_count']
    batches=load_records()['batches']
    lines=accepted_unit_lines(lock, total, english)
    vl_suffix = '.en' if english else ''
    lines += [
        '### LMDeploy · CUDA v2',
        '',
        f'[Qwen2-VL](../support/evidence/g-astra2-qwen2-vl-20261218{vl_suffix}.md) · '
        f'[Qwen2.5-VL](../support/evidence/g-astra2-qwen2-5-vl-20261218{vl_suffix}.md)',
        '',
        ('Both tests passed for the documented configurations. The original assertions and independent comparisons passed. '
         'Neither test trains or restores state. Separate latency checks failed. Neither test requires performance, and no speedup is claimed.'
         if english else '两项均按记录的限定配置完成验收，原断言和独立原生对照均通过。两项均无训练或状态恢复要求。单独测速未通过，原例未要求性能，不宣称加速。'),
        '',
    ]
    lines += ['<a id="streaming-split-319156"></a>', '', '### Qwen2-7B-Instruct · tests/train/test_sft.py::test_llm_streaming', '',
              ('[Three CUDA steps and timing data](../support/evidence/streaming-split-319156.json) each used one RTX 4090 on qh04. Native 313664.0 passed. Candidate 319065.0 completed 16 updates across 64 microbatches using 128-row FP32 cross-entropy tiles and releasing saved tensors after a single backward pass. The pytest run then failed because oneDNN was missing during the CPU LoRA merge. '
               'After merging the saved adapter offline with oneDNN 3.9.1, 319156.0 ran only the final inference call in 236 seconds, peaking at 15,150 MiB with zero fallbacks. Both replies to the greeting were nonempty and differed. No complete candidate pytest pass is counted.'
               if english else '[三个 CUDA 步骤与时序](../support/evidence/streaming-split-319156.json)均在 qh04 各用一张 RTX 4090。原生 313664.0 通过。候选 319065.0 按 128 行分块计算 FP32 交叉熵，在单次反向后释放保存的张量，完成 64 个微批次和 16 次更新。随后在 CPU 合并 LoRA 时因缺少 oneDNN 导致 pytest 失败。'
               '使用 oneDNN 3.9.1 离线合并保存的适配器后，319156.0 仅续跑最后的推理调用，用时 236 秒，峰值 15,150 MiB，回退计数为零。两端问候回复均非空，内容不同。候选未计整项通过。'), '',
              ('Input IDs, labels and masks matched across all microbatches. Maximum absolute differences were 0.001795 for microbatch loss and 0.001263 for final adapter values. Gradient norms differed from the first logged update. Full gradients and optimizer states were not verified. '
               'Loading four shards took about 88 seconds. Within the 134.06-second inference loop, 39 nonoverlapping cache file intervals totaled 131.54 seconds. These timestamps do not isolate compiler time or establish steady-state performance.'
               if english else '所有微批次的输入编号、标签和掩码一致。微批次损失与最终适配器参数的最大绝对差分别约为 0.001795 和 0.001263。梯度范数从首次记录的更新起就有差异，未验证完整梯度及优化器状态。'
               '四片权重加载约 88 秒。推理主循环用时 134.06 秒，其中 39 段互不重叠的缓存文件生成区间合计 131.54 秒。文件时间戳不能单独测定编译耗时或证明稳态性能。'), '']
    lines += [('The first microbatch loss was 0.33050391 for native and 0.33013940 for the candidate, before any optimizer update. '
               'Across 196 final LoRA pairs, the Frobenius norm of the update difference was 32.61% of the native LoRA update norm. '
               'In a symmetric decomposition, the B-factor term accounted for 99.86% of the squared difference norm. '
               'We report the cross term and checked each pair independently by QR decomposition. These measurements do not identify the first divergent layer.'
               if english else '首次优化器更新前，第一个微批次的原生损失为 0.33050391，候选为 0.33013940。'
               '汇总最终 196 组 LoRA 参数，两端增量之差的 Frobenius 范数为原生 LoRA 增量范数的 32.61%。'
               '对称分解中，B 因子差异项的平方范数占总差异平方范数的 99.86%。'
               '证据列出交叉项，并用 QR 分解逐组复核。现有记录无法确定最先出现差异的层。'), '']
    lines += ['### Qwen2.5-0.5B-Instruct · tests/train/test_channel.py::test_channel', '',
              ('[CUDA substitution](../support/evidence/channel-327043.en.md) · Both backends completed 93 updates with two synthetic channels. The original 7B case remains open.'
               if english else '[CUDA 替代配置](../support/evidence/channel-327043.md) · 两端均用双通道合成数据完成 93 次更新。7B 原例仍待验收。'), '']
    lines += ['### Qwen2-0.5B-Instruct · tests/train/test_packing.py::test_llm', '',
              ('[CUDA substitution](../support/evidence/packing-327240.en.md) · Both backends completed 21 updates, LoRA merging and 11 inference samples. The 7B case remains open.'
               if english else '[CUDA 替代配置](../support/evidence/packing-327240.md) · 两端均完成 21 次更新、LoRA 合并及 11 条推理。7B 原例仍待验收。'), '']
    lines += ['<a id="grpo-zero2-native-328131"></a>', '', '### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_zero2', '',
              ('[Native substitute 328131.0](../support/evidence/grpo-zero2-native-328131.json) used two RTX 4090 GPUs and DeepSpeed 0.19.7. The original 1.5B run ran out of memory on rank 1 during backward after two steps on both attempts. With 0.5B, both ranks passed pytest after 50 steps on 100 NuminaMath-TIR samples. Nine of 11 logged gradient norms were nonzero. Both optimizer shards passed integrity checks. Each rank reloaded the checkpoint and answered 1 + 1 correctly. The original configuration and Jittor agreement remain unverified.'
               if english else '[原生替代 328131.0](../support/evidence/grpo-zero2-native-328131.json) 使用两张 RTX 4090 和 DeepSpeed 0.19.7。原 1.5B 配置两次均在完成两步后于进程 1 反向传播时显存不足。0.5B 在 100 条 NuminaMath-TIR 样本上完成 50 步，两进程均通过 pytest。11 条日志中 9 条梯度范数非零，两个优化器分片均通过完整性校验。两进程重载检查点后均正确回答 1 + 1。原配置和 Jittor 对齐仍待验证。'), '']
    lines += ['<a id="grpo-vzero-native-328167"></a>', '', '### Qwen2.5-0.5B-Instruct · tests/train/test_grpo.py::test_llm_vllm_zero2', '',
              ('[Native substitute 328167.0](../support/evidence/grpo-vzero-native-328167.json) used two RTX 4090 GPUs with DeepSpeed 0.18.2 and colocated vLLM 0.21.0 in eager mode with sleep level 1 and model and optimizer offload. The original 1.5B run ran out of memory during the first AdamW update. With 0.5B, both ranks passed pytest after 50 steps on 100 NuminaMath-TIR samples. Ten of 11 logged gradient norms were nonzero. Both optimizer shards passed integrity checks. Each rank reloaded the checkpoint and answered 1 + 1 correctly. The original configuration and Jittor agreement remain unverified.'
               if english else '[原生替代 328167.0](../support/evidence/grpo-vzero-native-328167.json) 使用两张 RTX 4090 和 DeepSpeed 0.18.2。vLLM 0.21.0 同进程运行，使用即时执行、一级休眠及模型和优化器卸载。原 1.5B 配置在首次 AdamW 更新时显存不足。0.5B 在 100 条 NuminaMath-TIR 样本上完成 50 步，两进程均通过 pytest。11 条日志中 10 条梯度范数非零，两个优化器分片均通过完整性校验。两进程重载检查点后均正确回答 1 + 1。原配置和 Jittor 对齐仍待验证。'), '']
    lines += ['<a id="grpo-vl-native-328120"></a>', '', '### Qwen2-VL-2B-Instruct · tests/train/test_grpo.py::test_mllm_pt', '',
              ('[Native 328120.0](../support/evidence/grpo-vl-native-328120.json) passed pytest on two RTX 4090 GPUs. The run preserved inference column filtering and used model-generated positions for cached decoding. Position length went from 517 to 1. All 100 steps ran and checkpoint inference returned an image description. All 21 logged rewards and gradient norms were zero. The model files at steps 50 and 100 were identical. The optimizer files differed. Learning and Jittor agreement remain unverified.'
               if english else '[原生 328120.0](../support/evidence/grpo-vl-native-328120.json) 在两张 RTX 4090 上通过 pytest。加载检查点时保留推理列过滤，缓存解码采用模型生成的位置索引，长度从 517 变为 1。完成 100 步，末检查点推理返回图像描述。21 次日志的奖励和梯度范数均为零，第 50 和第 100 步模型文件相同，优化器文件不同。尚未证实有效学习或与 Jittor 对齐。'), '']
    lines += ['<a id="grpo-minimal-327685"></a>', '', '### Qwen2-0.5B · tests/train/test_grpo.py::test_grpo_minimal', '',
              ('[Two-step comparison](../support/evidence/grpo-minimal-327685.json) · Native 246821.0 and candidate 327685.0 passed pytest with different runtime fixes on two RTX 4090 GPUs each. Both candidate ranks reported zero backend fallbacks. All 336 saved adapter tensors matched. Both runs had zero rewards, losses and gradient norms throughout, and all 672 final AdamW moment tensors were zero. Completion lengths and the answer to the same inference prompt differed. Numerical and nonzero training agreement remain open.'
               if english else '[两步对比](../support/evidence/grpo-minimal-327685.json) · 原生 246821.0 和候选 327685.0 各使用两张 RTX 4090，在不同兼容修复下通过 pytest。候选两个进程的后端回退均为零。保存的 336 个适配器张量逐项一致。两端两步的奖励、损失和梯度范数均为零，最终 672 个 AdamW 矩张量也全零。生成长度和同一推理请求的回答有差异，数值对齐及非零更新仍未验证。'), '']
    lines += ['<a id="freeze-full-vit-328119"></a>', '', '### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_full_vit · 328119.0', '',
              ('[Five-step comparison](../support/evidence/freeze-full-vit-328119.json) · Both runs used two RTX 4090 GPUs and selected the same 385 vision tensors. Candidate 328119.0 used a serial loader and bounded L2 reduction. Pytest passed with zero backend fallbacks and saved four model shards, optimizer and scheduler. The first logged gradient norm was 136 on native 324945.0 and 62.14 on the candidate. Evaluation token accuracy was 0.5385 on both, but evaluation loss was 1.459 and NaN respectively. Numerical acceptance remains open.'
               if english else '[五步对比](../support/evidence/freeze-full-vit-328119.json) · 两端各使用两张 RTX 4090，选中相同的 385 个视觉张量。候选 328119.0 采用串行加载和分组 L2 归约，pytest 通过，后端回退为零，保存了四个模型分片、优化器和调度器。原生 324945.0 与候选首步梯度范数分别为 136 和 62.14，验证词元准确率均为 0.5385，验证损失分别为 1.459 和 NaN。数值验收未通过。'), '']
    lines += [('[Peer copy retry](../support/evidence/freeze-full-vit-328654.json) · After the copy began waiting for the destination compute stream, 328605.0 passed eight copy tests and both initial evaluation losses were finite. On two RTX 4090 GPUs, 328654.0 passed pytest, saved four model shards plus optimizer and scheduler states, and recorded zero backend fallbacks. Evaluation loss was 1.476 versus 1.459 on native 324945.0. First-step gradient norm (61.51 versus 136) and evaluation token accuracy (0.5769 versus 0.5385) still differ. Numerical acceptance remains open.'
               if english else '[跨卡复制复测](../support/evidence/freeze-full-vit-328654.json) · 复制前等待目标卡计算流后，328605.0 通过 8 项复制回归，两批初始验证损失均为有限值。328654.0 在两张 RTX 4090 上通过 pytest，保存四个模型分片、优化器和调度器状态，后端回退为零。候选与原生 324945.0 的验证损失分别为 1.476 和 1.459，首步梯度范数分别为 61.51 和 136，验证词元准确率分别为 0.5769 和 0.5385。数值验收仍未通过。'), '']
    lines += [('[BF16 LayerNorm training](../support/evidence/freeze-full-vit-330131.json) · On two RTX 4090 GPUs, 330131.0 passed pytest, completed five steps and saved four model shards plus optimizer and scheduler states. The serial loader run recorded 1,235 calls to the width-1280 path and zero fallbacks. Compared with native 324945.0, first-step gradient norm was 60.98 versus 136, evaluation loss was 1.479 versus 1.459, and evaluation token accuracy was 0.5769 versus 0.5385. Numerical parity remains unverified.'
               if english else '[BF16 层归一化训练](../support/evidence/freeze-full-vit-330131.json) · 330131.0 在两张 RTX 4090 上通过 pytest，完成五步并保存四个模型分片、优化器和调度器状态。候选串行加载数据，宽度 1280 的训练路径执行 1,235 次，回退为零。候选与原生 324945.0 的首步梯度范数分别为 60.98 和 136，验证损失分别为 1.479 和 1.459，验证词元准确率分别为 0.5769 和 0.5385。数值验收仍未通过。'), '']
    lines += [('[Serial data loading on both sides](../support/evidence/freeze-full-vit-330509.json) · Native 330509.0 and candidate 330131.0 each passed the five-step test on two RTX 4090 GPUs on qh09. The 21 image file hashes matched in order, as did the names and sizes of all 385 trainable tensors. Evaluation token accuracy was 0.5769 for both. Native and candidate evaluation losses were 1.469 and 1.479. First-step gradient norms still differed (137 and 60.98). The file checks do not establish equality of transformed inputs. Numerical acceptance remains open.'
               if english else '[双端串行加载对照](../support/evidence/freeze-full-vit-330509.json) · 原生 330509.0 和候选 330131.0 均在 qh09 使用两张 RTX 4090，通过五步测试。21 次图片读取的文件哈希顺序一致，385 个可训练张量的名称和大小相同。两端验证词元准确率均为 0.5769。原生与候选验证损失分别为 1.469 和 1.479，首步梯度范数仍有差异，分别为 137 和 60.98。文件核对尚不能证明预处理后的输入张量一致。数值验收仍未通过。'), '']
    lines += ['<a id="freeze-lora-vit-327884"></a>', '', '### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit · 327884.0', '',
              ('[Candidate 327884.0](../support/evidence/freeze-lora-vit-327884.json) passed pytest on two RTX 4090 GPUs with zero backend fallbacks. The loader used one worker with deferred prefetch. At each of five steps all 256 visual LoRA tensors changed and had finite gradients and both AdamW moments. The adapter was saved. Logged losses at steps 1 and 5 were 7.416 and 7.73. [Native 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) on one GPU logged 2.416 and 1.016. The native receipt captured only the parent process preview. Offline replay attributed 19 training reads to the worker and one read to validation. The reconstructed first update used seven images for native and three for the candidate. With the corrected sampler, offline replay matched all 19 training batches in order, 40 token and label records including validation, and 20 image grid and pixel records. The original native GPU batch trace is unavailable. The loss gap and resume behavior remain unresolved.'
               if english else '[候选 327884.0](../support/evidence/freeze-lora-vit-327884.json) 使用两张 RTX 4090，数据加载器以单工作线程延迟预取，通过 pytest，后端回退为零。5 步中每步均观测到全部 256 个视觉 LoRA 张量更新，梯度及 AdamW 两组矩均为有限值，已保存适配器。第 1 和第 5 步日志的损失为 7.416 和 7.73，[原生 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) 单卡对应值为 2.416 和 1.016。原生回执仅保留父进程预览。离线复核另见工作进程训练读图 19 次，验证读图 1 次。按重建顺序，首次更新涉及的图片数为原生 7 张、候选 3 张。采用修正后的采样器离线对照，19 个训练微批顺序、含验证集的 40 条词元和标签、20 张图的网格及像素摘要全部吻合。原生 GPU 作业未保留逐批记录，损失差异及恢复能力仍待核查。'), '']
    lines += [('[Evaluation audit](../support/evidence/freeze-vit-eval-327884.json) · Native 324801.0 logged 1.461. '
               'Both candidates 327606.0 and 327884.0 logged NaN despite successful pytest exits. '
               'Offline label selection retained 12 and 14 targets in both branches on both backends. '
               'The saved logs cannot locate the first nonfinite value. This case remains unaccepted.'
               if english else '[验证损失复核](../support/evidence/freeze-vit-eval-327884.json) · 原生 324801.0 为 1.461。'
               '候选 327606.0 和 327884.0 虽然 pytest 退出成功，验证损失均为 NaN。'
               '离线核对两端的标签裁剪逻辑，两条分支均保留 12 和 14 个目标。现有日志无法定位首个非有限值，该用例仍未验收。'), '']

    lines += ['<a id="freeze-lora-vit-327606"></a>', '', '### Qwen2-VL-7B-Instruct · tests/train/test_freeze.py::test_lora_vit', '',
              ('[Candidate 327606.0](../support/evidence/freeze-lora-vit-327606.json) passed pytest on two RTX 4090 GPUs with zero backend fallbacks after the cross-device scalar and cross-entropy checks passed. It completed five updates and saved an adapter. Only 256 LoRA tensors in visual blocks were trainable. The candidate used zero data loader workers instead of one. [Native 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) used one GPU. Original configuration and gradient and optimizer comparisons remain open.'
               if english else '[候选 327606.0](../support/evidence/freeze-lora-vit-327606.json) 在两张 RTX 4090 上通过跨卡标量和交叉熵检查后通过 pytest，后端回退为零。完成 5 步更新并保存适配器，仅视觉块内的 256 个 LoRA 张量可训练。候选数据加载进程数从 1 改为 0，[原生 324801.0](#execution-compat6-freeze-lora-vit-native-20270101) 使用单卡。原配置运行及梯度、优化器对比仍待验证。'), '']
    lines += ['<a id="sequence-resume-328964"></a>', '', '### Qwen2-0.5B · tests/train/test_resume_from_checkpoint.py::test_resume_from_checkpoint', '',
              ('[CUDA evidence](../support/evidence/sequence-resume-328964.json) · Native 327932.0 and candidate 328964.0 each passed on two RTX 4090 GPUs with sequence parallelism and packing. Both ranks trained to step 10 and resumed from step 5 in the same processes. At step 6, the absolute loss differences between uninterrupted and resumed training were 0 and 1.1921e-7 respectively, below 0.01. The candidate recorded zero fallbacks. L1 only. Across frameworks, the maximum loss difference reached 0.045733. Gradient norms and token accuracy also differed. Independent process restart and optimizer state parity remain unverified.'
               if english else '[CUDA 证据](../support/evidence/sequence-resume-328964.json) · 原生 327932.0 和候选 328964.0 均在两张 RTX 4090 上通过序列并行与样本打包测试。两个进程各自完成 10 步训练，再在原进程中从第 5 步恢复。第 6 步的连续训练与恢复训练损失绝对差分别为 0 和 1.1921e-7，均低于 0.01。候选零回退。仅确认 L1。跨框架最大损失差约 0.045733，梯度范数和 token 准确率也有差异。独立进程恢复及优化器状态对齐仍待验证。'), '']
    lines += ['<a id="kto-llm-327545"></a>', '', '### Qwen2-7B-Instruct · tests/train/test_kto.py::test_llm', '',
              ('[CUDA evidence](../support/evidence/kto-llm-327545.json) · Native 251356.0 and candidate 327545.0 each passed pytest on one RTX 4090. The candidate used a distinct training response for the single validation example’s KL comparison. It completed 13 updates, saved checkpoints at 5, 10 and 13, merged LoRA and produced one nonempty response with zero backend fallbacks. All 30 checkpoint files retained their hashes through the merge. L1 covers this adjusted run only. The native KL pair, gradients and optimizer states remain unverified for L2 and L3.'
               if english else '[CUDA 证据](../support/evidence/kto-llm-327545.json) · 原生 251356.0 与候选 327545.0 各在一张 RTX 4090 上通过 pytest。候选为唯一的验证样本选取一条不同的训练回答做 KL 对照，完成 13 次更新，在第 5、10、13 步保存，合并 LoRA 后生成一条非空回答，后端回退为零。合并前后 30 件检查点文件摘要一致。L1 仅限此次调整后的运行。原生 KL 配对、梯度与优化器状态尚未核对，L2 和 L3 待验。'), '']
    dpo_trace = json.loads((ROOT / 'support/evidence/dpo-mllm-327937.json').read_text())
    if (dpo_trace['official_credit'] or dpo_trace['exit'] != 1 or dpo_trace['fallback_after'] != 0
            or [r['step'] for r in dpo_trace['metrics'] if r['metric'] == 'eval_loss'
                and not r['within_tolerance']] != [5, 10, 13]):
        raise ValueError('Review the Qwen2-VL DPO resume comparison')
    lines += ['<a id="dpo-mllm-327937"></a>', '', '### Qwen2-VL-7B-Instruct · tests/train/test_rlhf.py::test_mllm', '',
              ('[Training and resume](../support/evidence/dpo-mllm-327937.json) used one RTX 4090 per run. Native 311073.0 ran out of memory on reload and 311312.0 ran inference separately. Candidate 327662.0 used a fused backward and projected only the supervised suffix. After 327846.0 stopped at update 12, 327937.0 restored 392 optimizer states at update 10 and counted the remaining microbatches in groups of 4, 4 and 2. It saved checkpoint 13 and merged LoRA. Reload ran out of memory with zero fallbacks. Validation loss exceeded tolerance at steps 5, 10 and 13. Final candidate loss was 0.59109 versus native 0.64674. In a fresh process, 328070.0 loaded the saved adapter, merged it and generated 27 tokens from 373 input tokens with zero fallbacks. Only counts could be compared with the native inference record. The original test remains open.'
               if english else '[训练与续跑对照](../support/evidence/dpo-mllm-327937.json) 每次使用一张 RTX 4090。原生 311073.0 重载时显存不足，311312.0 单独完成推理。候选 327662.0 使用融合反向，输出投影裁去未监督前缀。327846.0 停在第 12 步后，327937.0 从第 10 步恢复 392 项优化器状态，按 4、4、2 个微批累计，保存第 13 步检查点并合并 LoRA。重载时显存不足，回退为零。第 5、10、13 步验证损失均超差，末次候选为 0.59109，原生为 0.64674。另起进程的 328070.0 加载并合并已保存的适配器，输入 373 个词元，生成 27 个，回退为零。原生推理仅留计数可供对照。原例仍待验收。'), '']
    lines += [('[BF16 LayerNorm diagnostic](../support/evidence/dpo-mllm-328441.json) · On one RTX 4090, the same residual input produced two outputs across gradient modes. Preventing fusion into LayerNorm produced one output, also obtained by synchronizing the input. The first scaled microbatch loss changed from 0.17401570 (328270.0) to 0.17328697 (328441.0). Policy and reference matched at 23 of 24 observed layers. The final language normalization still differed. Seven CUDA LayerNorm tests passed. Full DPO acceptance remains open.'
               if english else '[BF16 LayerNorm 诊断](../support/evidence/dpo-mllm-328441.json) · 单张 RTX 4090 上，同一残差输入在两种梯度模式下产生两种输出。阻止跨层归一化融合后输出一致，与先同步输入的结果相同。首个微批缩放后损失从 0.17401570（328270.0）变为 0.17328697（328441.0）。策略与参考在 24 个观测位置中有 23 个一致，语言模型末层归一化仍有差异。7 项 CUDA LayerNorm 回归通过，DPO 整体验收仍待完成。'), '']
    lines += [('[Single-process retry](../support/evidence/dpo-mllm-328497.json) · With the BF16 LayerNorm fix, 328497.0 completed 13 steps on one RTX 4090 with zero backend fallbacks. Evaluation losses at steps 5, 10 and 13 were 0.615166, 0.618951 and 0.613979 versus 0.644718, 0.658619 and 0.646739 on native 311073.0. All three exceeded tolerance. Despite garbage collection, reloading the merged weights required a 130 MiB device copy with only 23 MiB free. Generation was not reached.'
               if english else '[同进程复测](../support/evidence/dpo-mllm-328497.json) · 修复 BF16 LayerNorm 后，328497.0 在单张 RTX 4090 上完成 13 步，后端回退为零。第 5、10、13 步验证损失分别为 0.615166、0.618951、0.613979，原生 311073.0 分别为 0.644718、0.658619、0.646739，三次均超差。执行垃圾回收后，重载合并权重时仍因显存只剩 23 MiB 而无法复制 130 MiB 数据，未进入生成阶段。'), '']
    lines += ['<a id="kto-mllm-328009"></a>', '', '### Qwen2-VL-7B-Instruct · tests/train/test_kto.py::test_mllm', '',
              ('[CUDA evidence](../support/evidence/kto-mllm-328009.json) · Native 250949.0 and candidate 328009.0 each passed pytest on one RTX 4090. The native job recorded matching SHA-256 digests for the test and the KTO, RLHF and SFT pipelines. Both runs used the same code to pair the single validation example with a different training response. The candidate used fixed-order vocabulary sums and recomputed gradients in blocks of up to 128 sequence positions. It completed 13 updates, saved checkpoints at 5, 10 and 13, merged LoRA and produced one nonempty response with zero backend fallbacks. All 30 checkpoint files retained their hashes through the merge. L1 covers this adjusted run only. The native KL pair, gradients and optimizer states remain unverified for L2 and L3.'
               if english else '[CUDA 证据](../support/evidence/kto-mllm-328009.json) · 原生 250949.0 与候选 328009.0 各在一张 RTX 4090 上通过 pytest。原生作业记录的测试文件及 KTO、RLHF、SFT 三个训练入口的 SHA-256 均与候选一致。两端都从训练集选取不同回答，为唯一的验证样本构造 KL 对照。候选按固定顺序对词表求和，每次最多重算 128 个序列位置的梯度。候选完成 13 次更新，在第 5、10、13 步保存，合并 LoRA 后生成一条非空回答，后端回退为零。合并前后 30 件检查点文件摘要一致。L1 仅限此次调整后的运行。原生 KL 配对、梯度与优化器状态尚未核对，L2 和 L3 待验。'), '']
    lines += ['<a id="hf-dpo-327297"></a>', '', '### Qwen2.5-3B-Instruct · tests/megatron/test_rlhf.py::test_hf', '',
              ('[CUDA evidence](../support/evidence/hf-dpo-327297.json) · [Native 321082.0](#execution-astra2-hf-dpo-native-321082) and candidate 327297.0 each passed the official HF DPO test on one RTX 4090 with 100 updates. The candidate recorded zero backend fallbacks. Inputs, labels, positions and step indices matched for all 1,598 microbatches. Maximum absolute differences were 0.0060131 for loss and 0.0024693 for final LoRA weights. L1 only. Native diagnostic 327742.0 matched initial LoRA weights across all 504 tensors. Gradient zero masks differed at 493 and 623 elements for updates one and two. AdamW states also differed. Native losses matched 321082.0 for the first 16 microbatches and diverged after the first update. The cause remains open.'
               if english else '[CUDA 证据](../support/evidence/hf-dpo-327297.json) · [原生 321082.0](#execution-astra2-hf-dpo-native-321082) 与候选 327297.0 各在一张 RTX 4090 上通过官方 HF DPO 测试，均完成 100 次更新。候选后端回退为零。全部 1598 个微批的输入、标签、位置和步号一致。损失与最终 LoRA 权重的最大绝对差分别为 0.0060131 和 0.0024693。仅确认 L1，原生补采 327742.0 与候选的 504 个 LoRA 张量初值完全一致。前两步梯度零值位置分别有 493 和 623 处差异，AdamW 状态也有差异。原生补采与 321082.0 的前 16 个微批损失完全一致，首次更新后出现偏差，原因待查。'), '']
    lines += ['<a id="pt-split-303481"></a>', '', '### Qwen2-7B-Instruct · tests/train/test_pt.py::test_llm', '',
              ('[Candidate run](../support/evidence/pt-candidate-327385.json). Step 327385.0 completed the original pytest on one RTX 4090 with zero recorded backend fallbacks. It matched all 50 native microbatch inputs and accumulation denominators, performed 13 updates, evaluated and saved at steps 5, 10 and 13, merged four shards and completed inference. The DataLoader emitted one warning about single-thread prefetching. The merge used generic CPU kernels in the original host merge phase. The largest absolute microbatch loss difference was 0.000852. Relative gradient L2 errors at microbatches 1, 7 and 50 were 27.52%, 24.73% and 24.77%. Gradient zero masks differed at all three observations. Numerical alignment and full acceptance remain open. No speed claim.\n'
               if english else '[候选运行记录](../support/evidence/pt-candidate-327385.json)。327385.0 在单张 RTX 4090 上通过同一次原始 pytest，后端回退计数为零。50 个微批的输入和累积归约分母均与原生一致，完成 13 次更新，在第 5、10、13 步评估并保存，合并权重写出四个分片后完成推理。DataLoader 提示使用单线程预取。原有主机合并阶段采用通用 CPU 算子。微批损失最大绝对差约 0.000852。第 1、7、50 微批的梯度相对 L2 误差分别为 27.52%、24.73%、24.77%，三次梯度的零值位置均有差异。数值对齐和完整验收仍未通过，不作性能声明。\n'),
              ('[Native PyTorch run](../support/evidence/pt-native-327304.json) on one RTX 4090. Step 294612.0 ran out of memory during backward. With expandable CUDA segments and 27 checkpoint inputs staged on the host only for microbatch 7, step 327275.0 completed training but ran out of memory loading the merged model. Step 327304.0 also collected unreachable trainer objects before inference. Allocated memory dropped from 14.43 GiB to 18.25 MiB. The original pytest passed with 50 microbatches, 13 updates, three evaluations, LoRA merge and inference. This record covers the native run only.'
               if english else '[原生 PyTorch 记录](../support/evidence/pt-native-327304.json)。单张 RTX 4090 上，294612.0 在反向传播时显存不足。327275.0 启用可扩展显存段，仅在第 7 个微批将 27 份检查点输入暂存到主机，完成训练后在加载合并模型时显存不足。327304.0 另在推理前回收不可达的训练对象，已分配显存从 14.43 GiB 降到 18.25 MiB。原生 pytest 通过，完成 50 个微批、13 次更新、三次评估、LoRA 合并和推理。该记录仅覆盖原生端。'), '',
              ('[Separate CUDA stages](../support/evidence/pt-split-303481.json) on one RTX 4090 per step. Step 303214.0 used an adapted allocator and chunked cross-entropy. It processed 99 training samples in 50 microbatches, made 13 AdamW updates and evaluated at steps 5, 10 and 13. The job failed while saving merged weights. Step 303481.0 resumed from checkpoint 13 and completed the LoRA merge and inference with one nonempty response. All ten checkpoint files matched the preflight hashes. The output manifest lists four merged shards. The two steps lack a single complete pytest run with JUnit, receipt and worker evidence. No acceptance credit.'
               if english else '[分阶段 CUDA 记录](../support/evidence/pt-split-303481.json)。两个步骤各使用一张 RTX 4090。303214.0 调整了显存分配器并分块计算交叉熵，处理 99 条训练样本、50 个微批次，完成 13 次 AdamW 更新，在第 5、10、13 步评估。作业在保存合并权重时失败。303481.0 从第 13 步检查点续跑，完成 LoRA 合并及推理，生成一条非空回复。检查点的 10 个文件均与续跑前的哈希一致，输出清单列出 4 个合并分片。缺少同一次完整 pytest 的 JUnit、回执和工作进程证据，不计入通过数。'), '']
    janus_link = f'../support/evidence/f-astra3-janus-profile-20261218{vl_suffix}.md'
    gemma_turns = '../support/evidence/gemma3-turns-306559.json'
    lines += ['<a id="gemma3-306559"></a>', '', '### Gemma 3 1B · test_llm.py::test_gemma3', '',
              ('[Template acceptance](../support/evidence/f-astra3-gemma3-llm-profile-20261219.en.md) · 247822.0 and 278070.0 passed the original Swift versus Jinja assertion on each backend. The cross-backend score check below failed.'
               if english else '[模板验收](../support/evidence/f-astra3-gemma3-llm-profile-20261219.md) · 247822.0 和 278070.0 各自通过 Swift 与 Jinja 的原始相等断言。下方跨后端分数检查未通过。'), '',
              (f'[Step 306559.0]({gemma_turns}) failed on one RTX 4090. Swift and Jinja received identical tokens and produced matching replies within each backend. On native PyTorch, 1,832,069 of 4,194,304 first-turn scores exceeded tolerance across templates despite identical top tokens at all 16 steps. All 128 second-turn score arrays matched across templates.'
               if english else f'[306559.0]({gemma_turns}) 使用一张 RTX 4090，执行失败。两端各自使用 Swift 和 Jinja 时，输入词元和回复均一致。原生 PyTorch 首轮 16 步的最高分词元一致，但两个模板的 4,194,304 个分数中有 1,832,069 个超差。第二轮 128 步的原生分数数组全部一致。'), '',
              ('Across backends the second replies differed. The archived observer recorded 14,491,849 scores outside tolerance out of 28,311,552 over 108 steps with matching input prefixes. Candidate arrays were unavailable for a recount. The cause remains open. No acceptance credit.'
               if english else '跨框架比较时，第二轮回复不同。历史记录中，输入前缀一致的 108 步共有 28,311,552 个分数，其中 14,491,849 个超差。候选数组未留存，无法独立重算超差数量。原因尚未确定，未计入验收。'), '']
    lines += [('[CUDA 13 candidate 318867.0](../support/evidence/gemma3-cuda13-318867.json) matched all 343 native state entries after FP32 SLEEF initialization. The job timed out after recording two score arrays. Both were byte-identical to the previous candidate. L2 remains incomplete.'
               if english else '[CUDA 13 候选 318867.0](../support/evidence/gemma3-cuda13-318867.json) 使用 FP32 SLEEF 初始化后，343 项状态均与原生一致。作业超时前只记录了两份分数数组，均与上次候选逐字节一致。L2 未完成。'), '']
    lines += [('The two archived Swift steps reproduced 173,279 and 177,709 scores outside tolerance, respectively, out of 262,144 per step. Where native Swift and Jinja scores were bitwise identical, 19,433 and 24,958 candidate scores still exceeded tolerance. Both top tokens matched. The second native template is a diagnostic comparison only.'
               if english else '复核首轮 Swift 前两步，每步 262,144 项，分别有 173,279 和 177,709 项超差。仅看原生 Swift 与 Jinja 分数逐位相同的位置，候选仍有 19,433 和 24,958 项超差。两步最高分词元均一致。原生 Jinja 仅用于分析模板差异。'), '']
    lines += ['<a id="janus-316591"></a>', '', '### Janus-Pro-1B', '',
              (f'[`test_deepseek_janus_pro_gene`]({janus_link}) produced the same two tokens. In steps 316432.0, 316437.0 and 316591.0, 41 of 204,800 scores exceeded tolerance. No L2 credit.'
               if english else f'[`test_deepseek_janus_pro_gene`]({janus_link}) 两个词元均一致。316432.0、316437.0 和 316591.0 复核的 204,800 个分数中有 41 个超差，未计入 L2。'), '']
    lines += [('[Three additional candidate runs](../support/evidence/janus-variants-322076.json) matched both native tokens. CUDA 13 (318715.0), full BF16 reduction (320939.0) and the standard FlashAttention entry (322076.0) had 2,592, 2,641 and 780 scores outside tolerance, respectively. The original candidate still had the fewest errors (41). None passed L2.'
               if english else '[三次候选补测](../support/evidence/janus-variants-322076.json) 的两个词元均与原生一致。CUDA 13（318715.0）、关闭 BF16 低精度归约（320939.0）和标准 FlashAttention 入口（322076.0）分别有 2,592、2,641、780 项分数超差。原候选的超差数量仍最少（41 项），均未通过 L2。'), '']
    lines += ['<a id="prefix-scores-312319"></a>', '',
              '### ' + ('Scores at matching prefixes' if english else '同一输入前缀下的分数对照'), '',
              ('[CodeGeeX4 template results](../support/evidence/e-astra2-codegeex4-profile-20261218.en.md) cover the two original template flows only. Both Jinja responses reached the token limit.'
               if english else '[CodeGeeX4 模板验收](../support/evidence/e-astra2-codegeex4-profile-20261218.md) 仅覆盖两种模板的原始流程。两端 Jinja 回复均达到生成上限。'), '',
              ('[Eight archived requests](../support/evidence/prefix-scores-312319.json) cover 311 generation steps with matching inputs. '
               'Each of the six jobs used one RTX 4090. All eight requests showed differences beyond the diagnostic threshold at the first token. '
               'Only the eighth token of the second CodeGeeX4 request had a different top prediction. Comparison stopped there for that request. '
               'These results do not establish L2 parity.'
               if english else '[八轮归档请求](../support/evidence/prefix-scores-312319.json) 共覆盖 311 个输入前缀一致的生成步骤。每个作业使用一张 RTX 4090。'
               '八轮在生成首个词元时均有分数超出诊断阈值。仅 CodeGeeX4 第二轮的第 8 个词元出现最高分预测分歧，该轮对照止于此处。三项均未通过 L2。'), '',
              ('| Model | Native → candidate | Scores above threshold / compared |' if english else '| 模型 | 原生 → 候选 | 超出诊断阈值的分数 / 可比分数 |'),
              '|---|---|---:|',
              '| Yi-VL-6B | 312050.0 → 312319.0 | 1,434,798 / 8,896,000 |',
              '| CodeGeeX4 | 312408.0 → 312409.0 | 5,317,579 / 23,793,664 |',
              '| Valley-Eagle-7B | 312834.0 → 312909.0 | 986,395 / 2,275,185 |', '',
              ('The FP64 diagnostic counts scores with `abs(candidate − native) > 0.01 + 0.01 × abs(native)`. The Valley row precedes the separate image check below.'
               if english else 'FP64 诊断统计满足 `abs(候选 − 原生) > 0.01 + 0.01 × abs(原生)` 的分数。表中的 Valley 结果来自下方图像补测之前的运行。'), '']
    lines += [('[CodeGeeX4 on CUDA 13](../support/evidence/codegeex4-318809.json) · Step 318809.0 reused native step 312408.0. All 284 state entries and three of four responses matched. The second response first diverged at token 26 instead of token 8. On the same 157 steps, the count above the diagnostic threshold rose from 5,317,579 to 5,416,233 of 23,793,664. L2 remains open.'
               if english else '[CodeGeeX4 的 CUDA 13 对照](../support/evidence/codegeex4-318809.json) · 318809.0 复用原生 312408.0。284 项模型状态和四次请求中的三次回复相同。第二次回复的首次分歧从第 8 个词元推迟到第 26 个。对照相同的 157 步，23,793,664 个分数中超出诊断阈值的数量从 5,317,579 增至 5,416,233。L2 仍未通过。'), '']
    lines += ['<a id="gpt-oss-check-313733"></a>', '', '### GPT-OSS-20B · MXFP4', '',
              ('CUDA v2 acceptance covers the identity assertion in the final message only. General quantization quality remains unverified.'
               if english else 'CUDA v2 仅验收最终消息中的身份回复断言，未验证通用量化质量。'), '',
              ('[Native 313435.0 and candidate 313733.0](../support/evidence/a-gpt-oss-profile-313733.en.md) produced identical tokens across 128 steps. '
               'The original FP32 comparison flagged 9,916,611 of 25,739,264 scores. The FP64 check above placed 2,978 of them exactly at the tolerance boundary, leaving 9,913,633 above it. '
               'The largest difference was 4.859375 at step 80. L2 still failed.'
               if english else '[原生 313435.0 与候选 313733.0](../support/evidence/a-gpt-oss-profile-313733.md) 的 128 个生成词元均相同。'
               '原 FP32 比较在 25,739,264 个分数中标出 9,916,611 项超差。按上方 FP64 公式复核，其中 2,978 项恰好位于容差边界，仍有 9,913,633 项超差。'
               '最大绝对差为 4.859375，出现在第 80 步。L2 仍未通过。'), '',
              ('[Offline recompilation](../support/evidence/gpt-oss-check-313733.json) reproduced all eight archived SM89 binaries byte for byte. Each native matrix kernel had 72 asynchronous copy instructions in PTX. '
               'The candidate kernels had none. Removing the divisibility information for the inner dimension K from a controlled set of eight native attributes also removed all 72 instructions. '
               'These static counts do not establish runtime cost or explain the score differences.'
               if english else '[离线重编](../support/evidence/gpt-oss-check-313733.json) 逐字节复现了归档的 8 个 SM89 二进制文件。原生的四种矩阵乘内核各有 72 条 PTX 异步拷贝指令，候选均为 0 条。'
               '在保留 8 项原生参数属性的对照中，仅移除内积维度 K 的整除信息，72 条指令就全部消失。静态指令数无法证明实际耗时或解释分数差异。'), '']
    lines += [('[Candidate 319859.0](../support/evidence/gpt-oss-rms-319859.json) used the original GPT-OSS RMSNorm forward method on one RTX 4090. '
               'All 460 state entries and 128 generated tokens matched native 313435.0. FP32 violations fell to 9,268,067 of 25,739,264. '
               'The FP64 check flagged 9,265,725 scores. The largest difference rose to 5.13427734375 at step 80. L2 still failed.'
               if english else '[候选 319859.0](../support/evidence/gpt-oss-rms-319859.json) 在单张 RTX 4090 上调用 GPT-OSS 原有的 RMSNorm 前向方法。'
               '460 项模型状态和 128 个生成词元均与原生 313435.0 一致。按原 FP32 口径，25,739,264 个分数中超差项降至 9,268,067。'
               'FP64 复核仍有 9,265,725 项超差。最大绝对差增至 5.13427734375，出现在第 80 步。L2 仍未通过。'), '']
    lines += ['<a id="qvl-lmdeploy-311553"></a>', '', '### Qwen-VL-Chat · LMDeploy', '',
              ('[CUDA v2 receipts](../support/evidence/qvl-numbered-324222.json) cover the original assertion that the pipeline and Swift captions match within each backend. '
               'Native 311553.0 and candidate 311520.0 passed pytest on qh10. Both identified a grey and white kitten. Only the native reply mentioned blue eyes. '
               'After an import failure in 324214.0, candidate 324222.0 on qh04 reused the original cache and ran only the pipeline with the picture number restored. '
               'Its 285 input tokens, 14 generated tokens and finite scores matched the archived Swift path. Each step used one RTX 4090. Candidate fallback count was zero. '
               'This adds no pytest run or cross-backend numerical credit. The test requires no training, recovery or performance measurement.'
               if english else '[CUDA v2 回执](../support/evidence/qvl-numbered-324222.json) 按原例验收各端管线与 Swift 图像描述相等。'
               '原生 311553.0 和候选 311520.0 均在 qh10 通过原始 pytest。两端均识别出灰白小猫，原生另提到蓝眼睛。'
               '324214.0 导入失败后，候选 324222.0 在 qh04 复用原缓存，仅补测恢复图片编号的管线。'
               '285 个输入词元、14 个生成词元和全部有限分数均与已存 Swift 路径一致。各步使用单张 RTX 4090，候选零回退。'
               '补测不新增 pytest 次数或跨端数值通过记录。原例无训练、恢复或性能要求。'), '',
              ('[Archived scores](../support/evidence/qvl-lmdeploy-311553.json) for `test_lmdeploy_vlm.py::test_qwen_vl` come from native 311553.0 and candidate 311520.0, each on one RTX 4090. '
               'The configurations differed. Swift input IDs and image ranges matched. The first 12 generated tokens agreed. Token 13 differed, so the comparison stops at that step. '
               'The FP64 check above flagged 1,210,165 / 1,975,168 scores, including 118,577 at step 1. The pipeline inputs had 285 and 280 tokens and were excluded. Cross-backend L2 remains open.'
               if english else '[归档分数](../support/evidence/qvl-lmdeploy-311553.json) 来自 `test_lmdeploy_vlm.py::test_qwen_vl` 的原生 311553.0 和候选 311520.0，各使用一张 RTX 4090。'
               '两端配置不同。Swift 路径的输入词元和图像区间一致，前 12 个生成词元相同，第 13 个不同，因此只比较到第 13 步。'
               '按上方 FP64 公式，超差分数为 1,210,165 / 1,975,168，首步即有 118,577 项超差。管线路径两端输入分别为 285 和 280 个词元，未纳入比较。跨框架 L2 仍未通过。'), '']
    lines += ['<a id="valley-image-318087"></a>', '', '### Valley-Eagle-7B', '',
              (f'[Earlier configuration](../support/evidence/f-astra3-valley-image-profile-20261219{vl_suffix}.md) · 277521.0 / 277776.0'
               if english else f'[历史配置](../support/evidence/f-astra3-valley-image-profile-20261219{vl_suffix}.md) · 277521.0 / 277776.0'), '',
              ('[Original CUDA runs](../support/evidence/prefix-scores-312319.json) · `tests/test_align/test_template/test_vision.py::test_valley` passed under v2 for the adapted configuration. '
               'Independent PyTorch 312834.0 on qh08 and Jittor 312909.0 on qh15 each passed pytest on one RTX 4090. '
               'Both greeted the user and identified the kitten. All 1,187 state entries, inputs and 15 generated IDs matched. '
               'All 2,275,185 scores per side were finite. Candidate fallbacks were zero. The helper returns text without a score assertion. '
               'The additional score check still failed. No training, recovery or performance target applies.'
               if english else '[原例 CUDA 记录](../support/evidence/prefix-scores-312319.json) · `tests/test_align/test_template/test_vision.py::test_valley` 按 v2 验收修复配置。'
               '独立原生 312834.0 在 qh08、候选 312909.0 在 qh15 各用一张 RTX 4090 通过 pytest。两端均完成问候并识别出小猫。'
               '1,187 项状态、输入及 15 个生成词元相同，每端 2,275,185 个分数全部有限，候选回退为零。原函数返回文本，没有分数断言。'
               '额外分数对照仍未通过。训练、恢复和性能均不适用。'), '',
              ('[Image scoring records](../support/evidence/valley-image-318087.json) reuse native 312834.0. Step 317952.0 captured the first reply before the vision kernel failed. '
               'Step 318087.0 reused that reply and ran only the image request with BF16 head templates 96 and 128. Each step used one RTX 4090. '
               'All 1,187 state entries and both replies matched. The FP64 diagnostic guard flagged 313,284 of 1,213,432 scores and 522,078 of 1,061,753 scores. '
               'The two steps do not constitute a full L2 pass.'
               if english else '[图像评分记录](../support/evidence/valley-image-318087.json) 复用原生 312834.0。317952.0 采集首轮回复后因缺视觉内核失败。'
               '318087.0 复用首轮回复，加载 96 和 128 维 BF16 模板，仅运行图像请求。每步各用一张 RTX 4090。'
               '1,187 项状态和两轮回复均相同。按 FP64 诊断口径，两轮分别有 313,284 / 1,213,432 和 522,078 / 1,061,753 个分数超差。分步结果不计 L2 通过。'), '']
    lines += ['### DeepSeek-R1-Distill-Qwen-1.5B', '',
              ('[Repaired template and scores](../support/evidence/e-astra3-deepseek-r1-profile-20261217.en.md) · 274291.0 passed the template assertion. Step 327121.0 matched all 47,100,160 scores saved by the native phase of 306558.0. The prior candidate failed.'
               if english else '[模板修复及数值对照](../support/evidence/e-astra3-deepseek-r1-profile-20261217.md) · 274291.0 通过模板断言。327121.0 与 306558.0 原生阶段保存的 47,100,160 个分数完全一致。旧候选失败记录保留。'), '']
    lines += ['### InternLM-Chat-7B', '',
              ('[Default template](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.en.md) · Native 253519.0 and Jittor 274437.0 each completed both turns. Step 327087.0 captured the replies with legacy caches. This covers template behavior only.'
               if english else '[默认模板](../support/evidence/e-astra2-internlm-chat7b-profile-20261217.md) · 原生 253519.0 与候选 274437.0 完成两轮对话，327087.0 使用传统缓存补采回复。仅验收修复配置下的模板功能。'), '']
    lines += ['### InternLM3-8B', '',
              ('[ChatML template repair](../support/evidence/e-astra2-internlm3-profile-20261217.en.md) · PyTorch 253709.0 and Jittor 274404.0 passed the Swift/Jinja comparison. In 326918.0 each backend requested a description of the missing image. Wording differed across backends. No numerical or performance claim.'
               if english else '[ChatML 模板修复](../support/evidence/e-astra2-internlm3-profile-20261217.md) · 原生 253709.0 与 Jittor 274404.0 各自通过 Swift 与 Jinja 回复相等断言。326918.0 补采时，两端均说明看不到图片并请求描述，措辞有差异。未计数值或性能通过。'), '']
    lines += ['### MiniCPM4-0.5B', '',
              ('[MiniCPM4 repaired template](../support/evidence/e-astra3-minicpm4-profile-20261217.en.md) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09). Both passed Swift and Jinja reply equality. The requests for clarification differed across backends. The unmodified template failed in 304618.0. No numerical or performance credit.'
               if english else '[MiniCPM4 修复模板](../support/evidence/e-astra3-minicpm4-profile-20261217.md) · 324267.0 (cscg-qh04) / 274291.1 (cscg-qh09)。双端各自通过 Swift 与 Jinja 回复相等断言。两端请求补充信息的措辞不同。未修复模板 304618.0 失败。未计数值和性能通过。'), '']
    lines += ['<a id="telechat2-318125"></a>', '', '### TeleChat2-7B-32K', '',
              ('[Pinned pytest receipts](../support/evidence/e-astra2-telechat2-profile-20261219.en.md) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17). Both backends returned the same greeting with Swift and Jinja. Both independent score comparisons exceeded tolerance.'
               if english else '[固定源码 pytest 回执](../support/evidence/e-astra2-telechat2-profile-20261219.md) · 324246.0 (cscg-qh04) / 318125.0 (cscg-qh17)。两端 Swift 和 Jinja 均回复相同问候。两次独立数值对照仍未通过。'), '',
              ('Earlier candidate run [Step 318125.0](../support/evidence/telechat2-318125.json) passed the original template assertion on one RTX 4090. '
               'The FP16 loader adaptation disabled automatic graph replay during inference, without reading intermediate layers. '
               'Swift and Jinja matched all 21 input and 9 generated tokens with zero backend fallbacks. '
               'The replies matched observed run 279415.0. This does not establish that intermediate values are finite or that native scores match. '
               'Fixed-build and performance totals are unchanged.'
               if english else '此前的候选运行 [318125.0](../support/evidence/telechat2-318125.json) 在单张 RTX 4090 上通过原模板断言。'
               '沿用加载器修复和 FP16，仅在推理时关闭自动图回放，无逐层观测。'
               'Swift 与 Jinja 的 21 个输入词元、9 个生成词元逐项相同，后端回退为零。'
               '回复与带观测的 279415.0 一致。本次功能测试未检查中间值或原生分数。固定版和性能统计不变。'), '']
    lines += [('[FP16 score comparison](../support/evidence/telechat2-l2-318178.json) failed L2. Native 318177.0 used FlashAttention 2.8.3.post2 instead of the earlier 2.8.4. '
               'Each step used one RTX 4090. All 303 parameters matched the converted checkpoint on both sides. '
               'Candidate 318178.0 logged a cast overflow warning, but all collected logits were finite. '
               'Both templates matched all nine generated tokens. In each template, 678,243 of 1,179,648 scores exceeded tolerance starting at the first token. The largest absolute difference was 0.03125.'
               if english else '[FP16 分数对照](../support/evidence/telechat2-l2-318178.json) 未通过 L2。原生 318177.0 使用 FlashAttention 2.8.3.post2，历史功能测试使用 2.8.4。'
               '两端各用一张 RTX 4090，303 个参数均与转换后的权重一致。候选 318178.0 记录了类型转换溢出警告，采集的分数全部有限。'
               '两条模板各 9 个生成词元均相同。每条模板从首个词元开始出现超差，1,179,648 个分数中有 678,243 个超差，最大绝对差为 0.03125。'), '']
    lines += [('[Ordered FP16 RMSNorm](../support/evidence/telechat2-ordered-318836.json) also failed L2. '
               'Candidate 318836.0 reused native scores from 318177.0. Both templates produced the same tokens and replies as the reference. '
               'Each had 688,025 of 1,179,648 scores outside tolerance, up 9,782 from 318178.0. The maximum absolute error was 0.0361328125. '
               'All scores were finite despite a cast overflow warning.'
               if english else '[FP16 有序 RMSNorm](../support/evidence/telechat2-ordered-318836.json) 仍未通过 L2。'
               '候选 318836.0 复用原生 318177.0 的分数。两种模板的词元和回复均与原生一致。'
               '每种模板的 1,179,648 个分数中有 688,025 个超差，比 318178.0 多 9,782 个，最大绝对误差为 0.0361328125。'
               '日志有类型转换溢出警告，全部分数均为有限值。'), '']
    lines += [('[Megrez-3B-Omni](../support/evidence/f-astra3-megrez-omni-profile-20261218.en.md) · 276893.0 and 277131.0 matched the 99-character image and audio assertion. A separate score check timed out.'
               if english else '[Megrez-3B-Omni](../support/evidence/f-astra3-megrez-omni-profile-20261218.md) · 276893.0 和 277131.0 均通过图像与音频联合输入的 99 字全文断言。独立分数对照超时。'), '']
    lines += [('### CUDA vision tests by configuration' if english else '### 按配置验收的 CUDA 视觉单测'), '',
              ('Each step used one RTX 4090. Reply comparisons cover the logged Swift messages. '
               'Only the original test counts. No model L2, training or performance credit.'
               if english else '每个 Step 使用一张 RTX 4090。跨端对照范围为 Swift 日志中的回复。仅按原例验收，未计模型 L2、训练或性能。'), '',
              ('| Test | Native | Jittor | Original check | Same replies across backends |' if english else
               '| 用例 | 原生 | Jittor | 原例核查 | 跨端回复相同 |'), '|---|---|---|---|---|']
    for node, pair in versioned_vision_pairs().items():
        link = '../' + pair['file'].removesuffix('.json') + ('.en.md' if english else '.md')
        a, b = pair['runs']
        steps = [r['step'] + ' (' + r['host'].removeprefix('cscg-') + ')' for r in (a, b)]
        if node.endswith('::test_gemma3n'):
            check = ('200-character prefix with read-only hooks. 282934.0 failed without hooks' if english
                     else '带只读钩子的 200 字符前缀。无钩子 282934.0 失败')
            same = 'No' if english else '否'
        else:
            check = str(pair['characters']) + (' characters, full reply' if english else ' 字符全文')
            same = 'Yes' if english else '是'
        lines.append(f"| [{node.split('::')[-1]}]({link}) | {steps[0]} | {steps[1]} | {check} · Transformers {a['version']} | {same} |")
    for node, pair in {**vision_pairs(), **loader_vision_pairs()}.items():
        suffix = '.en.md' if english else '.md'
        link = '../' + pair['file'].removesuffix('.json') + suffix
        runs = [r['step'] + ' (' + r['host'].removeprefix('cscg-') + ')' for r in pair['runs']]
        same = ('Yes' if english else '是') if pair['text_equal'] else ('No' if english else '否')
        check = pair['en' if english else 'zh']
        lines.append(f"| [{node.split('::')[-1]}]({link}) | {runs[0]} | {runs[1]} | {check} | {same} |")
    lines += ['', '### Other CUDA checks' if english else '### 其他 CUDA 复核', '']
    lines += [('[InternVL3-8B](../support/evidence/b-astra2-internvl3-8b-profile-20261218.en.md) · 249391.0 / 277208.0. '
               'Both templates matched on the 48-character follow-up across both backends.'
               if english else '[InternVL3-8B](../support/evidence/b-astra2-internvl3-8b-profile-20261218.md) · 249391.0 / 277208.0。'
               '两端两套模板的带图追问均返回相同的 48 字符。'), '',
              ('[Qwen3-VL-4B](../support/evidence/f-astra3-qwen3-vl-profile-20261218.en.md) · 271505.0 / 276128.0. '
               'Default, Jinja and HF replies matched within each backend. Wording differed across backends.'
               if english else '[Qwen3-VL-4B](../support/evidence/f-astra3-qwen3-vl-profile-20261218.md) · 271505.0 / 276128.0。'
               '各端默认模板、Jinja 与 HF 回复相等，跨端措辞不同。'), '']
    lines += [('[HunyuanOCR](../support/evidence/f-astra3-hunyuanocr-profile-20261218.en.md) · 275348.0 / 275444.0. '
               'Both templates returned the same 266 characters on both backends. Only the scoped text assertion counts.'
               if english else '[HunyuanOCR](../support/evidence/f-astra3-hunyuanocr-profile-20261218.md) · 275348.0 / 275444.0。'
               '两端两套模板的 266 字回复相同，仅验收限定配置的文本断言。'), '']
    lines += [('[UI-TARS](../support/evidence/f-astra3-ui-tars-profile-20261218.en.md) · 275432.0 / 275619.0. '
               'Both templates returned the same click at (246, 113) on both backends. Only the scoped text assertion counts.'
               if english else '[UI-TARS](../support/evidence/f-astra3-ui-tars-profile-20261218.md) · 275432.0 / 275619.0。'
               '两端两套模板的回复均为点击 (246, 113)，仅验收限定配置的文本断言。'), '']
    lines += [('[Qwen2.5-VL video](../support/evidence/cuda-unit-312953.en.md) · 307014.0 / 312953.0. '
               'Both passed the full text assertion. Load checks 324037.0 and 324056.0 matched all 824 source tensors. '
               'The unused language cache differs. No full sequence score credit.'
               if english else '[Qwen2.5-VL 视频](../support/evidence/cuda-unit-312953.md) · 307014.0 / 312953.0。'
               '双端全文断言通过。324037.0 与 324056.0 核对全部 824 个源张量。未使用的语言缓存有差异，不计全序列分数通过。'), '']
    lines += [('[DeepSeek-OCR](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.en.md) · 274299.0 / 277991.0. '
               'Both backends matched all 420 characters with FlashAttention 2.'
               if english else '[DeepSeek-OCR](../support/evidence/f-astra3-deepseek-ocr-profile-20261219.md) · 274299.0 / 277991.0。'
               '双端均使用 FlashAttention 2，全文 420 字与原断言一致，仅验收限定配置的文本断言。'), '']
    lines += [('[Ovis2](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.en.md) · 278141.0 / 278701.0. '
               'Both backends matched the original 200-character prefix using math SDPA.'
               if english else '[Ovis2](../support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.md) · 278141.0 / 278701.0。'
               '两端使用数学 SDPA，前 200 字符与原断言一致，仅验收限定配置的文本断言。'), '']
    lines += [('[dots.ocr](../support/evidence/f-astra3-dots-ocr-profile-20261218.en.md) · 275359.0 / 275802.0. '
               'Swift and Jinja matched within each backend. Replies differed across backends. Only the scoped text assertion counts.'
               if english else '[dots.ocr](../support/evidence/f-astra3-dots-ocr-profile-20261218.md) · 275359.0 / 275802.0。'
               '两端各自的两套模板回复相同，跨端回复不同，仅验收限定配置的文本断言。'), '']
    lines += [('[Unlimited-OCR](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.en.md) · 275395.0 / 278000.0. '
               'Both printed OCR text and reached the original generation limit inside the sixth box.'
               if english else '[Unlimited-OCR](../support/evidence/f-astra3-unlimited-ocr-profile-20261219.md) · 275395.0 / 278000.0。'
               '双端均打印识别文本并在第六个框内达到原生成上限。仅验收原打印用例。'), '']
    lines += [('[Janus-Pro-7B](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.en.md) · 278103.0 / 278399.0. '
               'Both backends matched all 114 characters with math SDPA.'
               if english else '[Janus-Pro-7B](../support/evidence/f-astra3-janus-pro-cu13-profile-20261219.md) · 278103.0 / 278399.0。'
               '双端均使用数学 SDPA，全文 114 字符与原断言一致，仅验收限定配置的文本断言。'), '']
    lines += ['<a id="chatglm4-317620"></a>', '', '### ChatGLM4', '',
              ('[Two-turn agent and template comparisons](../support/evidence/chatglm4-317620.json) each used one RTX 4090 per step. Native steps 317620.0 and 317621.0 used model-managed KV tuples after empty caches broke 317551.0 and 317540.0. Agent candidate 317550.0 matched all 70 tokens and both messages, but 6,166,719 of 10,608,640 scores exceeded tolerance. Template candidate 317539.0 failed the original assertion. Swift and Jinja diverged at token 32 of turn two. Neither case passed L2.'
               if english else '[工具调用与模板对照](../support/evidence/chatglm4-317620.json) 每步各用一张 RTX 4090。原生 317551.0、317540.0 因空缓存失败，改用模型自行创建的元组缓存后，317620.0、317621.0 完成评分。工具调用候选 317550.0 两轮消息和 70 个词元一致，10,608,640 个分数中 6,166,719 个超差。模板候选 317539.0 未通过原断言，Swift 与 Jinja 在第二轮第 32 个词元分歧。两项均未通过 L2。'), '']
    lines += [('[Pinned template test](../support/evidence/e-astra2-chatglm4-profile-20261218.en.md) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04). Both passed the original assertion. Both requested an image description with different wording.'
               if english else '[固定版模板验收](../support/evidence/e-astra2-chatglm4-profile-20261218.md) · 324054.0 (cscg-qh10) / 317820.0 (cscg-qh04)。双端均通过原断言。两端均请求图片描述，第二轮措辞存在差异。'), '']
    lines += [('The [BF16 template rerun](../support/evidence/chatglm4-317820.json) passed the original assertion on one RTX 4090 in step 317820.0. '
               'With CUDA threads set to 1024, shared reduction mode 2 and lazy execution disabled, Swift and Jinja matched all 56 score vectors. '
               'The rotary cache and TorchScript adaptations remained in place. Against 317621.0, token 32 of turn two differed and 7,278,364 of 14,548,992 scores over shared prefixes exceeded the comparison limits. '
               'This adds no unmodified baseline or L2 credit.'
               if english else '[BF16 模板补测](../support/evidence/chatglm4-317820.json) 在单张 RTX 4090 上通过原断言。'
               '317820.0 保留旋转缓存和 TorchScript 适配，使用 1024 线程、共享归约模式 2 并关闭延迟执行。Swift 与 Jinja 的 56 组分数逐值相同。'
               '与原生 317621.0 比较，第二轮第 32 个词元不同，共同前缀下 14,548,992 个分数中有 7,278,364 个超差。固定版和 L2 通过数不变。'), '']
    lines += [('[CUDA 13 template comparison](../support/evidence/chatglm4-318770.json) · Candidate step 318770.0 reused native step 317621.0 and ran on one RTX 4090 without fallback. With cuBLAS 13.1.0.3 and lossless BF16 rotary buffer conversion, Swift and Jinja matched all 110 generated tokens and both replies. Of 16,670,720 scores, 7,641,714 exceeded tolerance (maximum absolute difference 0.296875). L2 remains open. The original test was not repeated.'
               if english else '[CUDA 13 模板数值对照](../support/evidence/chatglm4-318770.json) · 候选 318770.0 复用原生 317621.0，单张 RTX 4090，零回退。使用 cuBLAS 13.1.0.3 和无损 BF16 旋转位置缓冲区转换后，Swift 与 Jinja 共 110 个生成词元及两轮回复均一致。16,670,720 个分数中有 7,641,714 个超差，最大绝对差 0.296875。L2 仍未通过，未重跑原例。'), '']
    lines += [('[Agent 318895.0](../support/evidence/chatglm4-agent-318895.json) used shared reduction on one RTX 4090. The first 18 generated tokens matched 317620.0. At token 19 the candidate chose realtime_aqi for Beijing instead of weather for both cities. Across 19 comparable steps, 1,579,578 of 2,879,488 scores exceeded tolerance. The second prompts differed. L2 failed.'
               if english else '[工具调用 318895.0](../support/evidence/chatglm4-agent-318895.json) 使用单张 RTX 4090 和共享归约。前 18 个生成词元与原生 317620.0 一致。第 19 个词元起发生分歧，原生调用 weather 查询两座城市，候选调用 realtime_aqi 只查北京。19 个可比步骤中，2,879,488 个分数有 1,579,578 个超差。第二轮输入不同，L2 未通过。'), '']
    lines += ['<a id="mimo-317410"></a>', '', '### MiMo-7B-RL-0530', '',
              ('[Pinned template test](../support/evidence/e-astra2-mimo-profile-20261218.en.md) · 324041.0 (cscg-qh06) / 317410.0 (cscg-qh15). Both passed the original assertion. Both reached the 128-token cap while reasoning. Final answers were not evaluated.'
               if english else '[固定版模板验收](../support/evidence/e-astra2-mimo-profile-20261218.md) · 324041.0 (cscg-qh06) / 317410.0 (cscg-qh15)。双端均通过原断言。两端均在思考段达到 128 词元上限，未验证最终回答。'), '',
              ('[Candidate 317410.0 and native scores 317411.0](../support/evidence/mimo-scores-317410.json) each used one RTX 4090. The pinned BF16 candidate passed the original Swift/Jinja assertion without fallback. Native pytest 253602.0 was reused. All 451 parameters matched. For each template the first 128 steps matched exactly. On the second prompt, 979,685 of 1,820,160 scores exceeded the bounds over 12 matching prefixes. Token 12 diverged. L2 failed.'
               if english else '[候选 317410.0 和原生评分 317411.0](../support/evidence/mimo-scores-317410.json) 各用一张 RTX 4090。固定版 BF16 候选通过 Swift 与 Jinja 回答一致的原断言，零回退。复用原生 253602.0。451 个参数一致。两种模板的首轮 128 步分数均逐值相同。第二轮各有 12 步前缀相同，其中 1,820,160 个分数有 979,685 个超差，第 12 个生成词元分歧。L2 未通过。'), '']
    lines += [('[Second-turn comparison](../support/evidence/mimo-split-318738.json) · Step 318738.0 used one RTX 4090, CUDA 13.0 and cuBLAS 13.1.0.3 with zero fallbacks. Both templates reused the verified conversation and all 168 input tokens. All 38,830,080 second-turn BF16 scores matched native step 317411.0 exactly. Including the first turn from 317410.0, all 77,660,160 scores matched across 512 steps. The turns used different candidate configurations, so the pinned L2 count is unchanged.'
               if english else '[第二轮补测](../support/evidence/mimo-split-318738.json) · 318738.0 使用单张 RTX 4090、CUDA 13.0 和 cuBLAS 13.1.0.3，回退 0 次。两种模板均复用已核验的对话和全部 168 个输入词元。第二轮 38,830,080 个 BF16 分数与原生 317411.0 逐值相同。合计 317410.0 的首轮，两种模板共 512 步、77,660,160 个分数全部一致。两轮候选配置不同，固定版 L2 计数不变。'), '']
    lines += [('[CUDA 13 comparison](../support/evidence/mimo-cu13-318948.json) · Steps 318948.0 and 318738.0 each used one RTX 4090. Both loaded the same four Jittor and FlashAttention libraries with zero fallbacks. The first reply matched the context used for the second turn. All 77,660,160 BF16 scores across both templates matched 317411.0 exactly. Native pytest 253602.0 moved two imports and logger initialization to module scope. The helper and test ASTs match the pinned source. These separate scoring runs do not change the earlier failure or the pinned count.'
               if english else '[CUDA 13 同配置对照](../support/evidence/mimo-cu13-318948.json) · 首轮 318948.0 与第二轮 318738.0 各用一张 RTX 4090，实际加载的四个 Jittor 与 FlashAttention 动态库一致，均无回退。首轮回复与第二轮使用的历史消息一致。两种模板共 77,660,160 个 BF16 分数与 317411.0 逐值一致。历史原生 253602.0 将两条导入和日志初始化移至模块作用域，辅助函数与测试函数的语法树均与固定版一致。保留此前的数值失败，分轮补测未改变固定版计数。'), '']
    lines += [('[MiMo timing](../support/evidence/mimo-timing-322364.json) · Step 322364.0 ran both backends on the same RTX 4090. Each sample sums the synchronized two-turn Swift and Jinja calls, excluding loading. After two warmups, five samples gave medians of 12.3805 s for native and 19.5195 s for the candidate (1.577×). Peak memory sampled every 100 ms including loading was 15516 and 15658 MiB (1.009×). All 28 requests per backend matched the archived prompt and generation IDs. The candidate recorded zero fallbacks. The adapted CUDA 13 configuration met the 3× time and 2× memory limits. The pinned count is unchanged.'
               if english else '[MiMo 同卡计时](../support/evidence/mimo-timing-322364.json) · 322364.0 在同一张 RTX 4090 上依次运行两端。每个样本合计 Swift 和 Jinja 两套模板的双轮同步耗时，排除加载。每端预热 2 次、计时 5 次，原生与候选中位数分别为 12.3805 秒和 19.5195 秒，耗时比 1.577。含加载期每 100 毫秒采样的显存峰值分别为 15516 和 15658 MiB，比值 1.009。每端 28 次请求的输入与生成词元均与归档一致，候选零回退。CUDA 13 修复配置满足 3 倍耗时、2 倍显存限值，固定版计数不变。'), '']
    lines += [('[CUDA 13 direct packed adapter](../support/evidence/mimo-direct-322391.json) · Step 322391.0 on one RTX 4090 reused the 168-token second-turn prompt and native reference 317411.0. Both templates diverged at token 12. Each had 933,486 of 1,820,160 scores outside the BF16 tolerance through that step. The first step already had a maximum absolute difference of 0.5. The four loaded libraries matched 318738.0, but the physical GPUs differed. The earlier match applies only to the separate prefill and decode paths. No additional acceptance credit.'
               if english else '[CUDA 13 默认 packed 入口](../support/evidence/mimo-direct-322391.json) · 322391.0 在一张 RTX 4090 上复用第二轮 168 个提示词元及原生 317411.0。两套模板均在第 12 步选词分歧。比较至该步，每套模板 1,820,160 个分数中有 933,486 个超出 BF16 容差，首步最大绝对差已达 0.5。实际加载的四个库与 318738.0 一致，物理卡不同。此前逐值一致的结论仅适用于预填充与解码分开分派的配置，验收计数不变。'), '']
    lines += [('[MiMo with square causal prefill](../support/evidence/mimo-packed-323521.json) · Step 323521.0 reused the Guard split-KV fix from King-Wood-Shen/jittor commit 873ab3b in the CUDA 13 direct packed path. On one RTX 4090, both templates matched native step 317411.0 for all 128 second-turn tokens and all 38,830,080 BF16 scores. The run recorded zero fallbacks and a sampled peak of 15,662 MiB. This result covers the second turn only. First-turn scores and timings from other configurations remain separate.'
               if english else '[MiMo 方阵因果预填充](../support/evidence/mimo-packed-323521.json) · 323521.0 在 CUDA 13 的直接 packed 路径复用 King-Wood-Shen/jittor 提交 873ab3b 的 Guard 分块修复。单张 RTX 4090 上，两套模板第二轮各 128 个词元和全部 38,830,080 个 BF16 分数均与原生 317411.0 逐值一致。回退 0 次，显存采样峰值 15,662 MiB。本次仅验第二轮，其他配置的首轮评分和计时单列。'), '']
    lines += [('[MiMo two-turn score comparison](../support/evidence/mimo-packed-323539.json) · Step 323539.0 supplied the first turn for the same direct packed fix as 323521.0. Each step used one RTX 4090. The four loaded library hashes matched, and the first response matched the second prompt history. Across Swift and Jinja, all 512 generated tokens and 77,660,160 BF16 scores matched native step 317411.0 exactly. The two turns ran separately. The fixed-version acceptance count is unchanged.'
               if english else '[MiMo 两轮分数对照](../support/evidence/mimo-packed-323539.json) · 323539.0 补齐 323521.0 同一直接 packed 修复配置的首轮。两次各用一张 RTX 4090，四个加载库的摘要一致，首轮回复与第二轮输入历史一致。Swift 和 Jinja 两套模板共 512 个生成词元及 77,660,160 个 BF16 分数与原生 317411.0 逐值一致。两轮分别运行，固定版验收计数不变。'), '']
    lines += [('[MiMo direct packed timing](../support/evidence/mimo-timing-323546.json) · Step 323546.0 ran both backends on the same RTX 4090. Each sample sums the synchronized two-turn Swift and Jinja calls, excluding loading. After two warmups, five samples gave medians of 12.6869 s for native and 20.4294 s for the candidate (1.610×). Peak memory sampled every 100 ms including loading was 15516 and 15658 MiB (1.009×). All 28 requests per backend matched the archived prompt and generation IDs. The candidate recorded zero fallbacks. The CUDA 13 configuration with the Guard prefill fix met the 3× time and 2× memory limits. The pinned count is unchanged.'
               if english else '[MiMo 直接 packed 同卡计时](../support/evidence/mimo-timing-323546.json) · 323546.0 在同一张 RTX 4090 上依次运行两端。每个样本合计 Swift 和 Jinja 两套模板的双轮同步耗时，排除加载。每端预热 2 次、计时 5 次，原生与候选中位数分别为 12.6869 秒和 20.4294 秒，耗时比 1.610。含加载期每 100 毫秒采样的显存峰值分别为 15516 和 15658 MiB，比值 1.009。每端 28 次请求的输入与生成词元均与归档一致，候选零回退。复用 Guard 预填充修复的 CUDA 13 配置满足 3 倍耗时、2 倍显存限值，固定版计数不变。'), '']
    offload_link_314602 = f'../support/evidence/cuda-unit-314602{vl_suffix}.md'
    lines += ['<a id="offload-314602"></a>', '', '### MiniCPM-V 2.5', '',
              (f'[`test_minicpmv_2_5`]({offload_link_314602}) passed with runtime fixes in 314545.0 and 314602.0, each on one RTX 4090. In 316273.0 and 316274.0 all 64 tokens matched, but scores differed. [Native 317251.0](../support/evidence/minicpmv25-scores-317251.json) matched the V1 runner, Triton attention and synchronous scheduling of 316274.0. All 64 tokens still matched. Scores beyond tolerance fell from 6,919 to 3,409 of 8,208,384. The two native runs differed beyond tolerance at 3,291 positions. Of 1,157,251 positions where they agreed exactly, the candidate exceeded tolerance at 7. L2 failed. The scoped text test is accepted under v2.'
               if english else f'[`test_minicpmv_2_5`]({offload_link_314602}) 修复配置功能通过。314545.0 和 314602.0 各用一张 RTX 4090，独立对照 316273.0 和 316274.0 的 64 个词元均一致，分数有差异。[原生 317251.0](../support/evidence/minicpmv25-scores-317251.json) 与 316274.0 统一使用 V1、Triton 注意力和同步调度后，64 个词元仍一致，8,208,384 个分数中的超差项从 6,919 降至 3,409。两次原生运行之间有 3,291 个分数超差。在两次原生分数完全相同的 1,157,251 个位置中，候选仍有 7 个超差。L2 未通过，按 v2 验收限定配置文本原例。'), '']
    lines += [('[MiniCPM-V 2.5 score comparison](../support/evidence/minicpmv25-variants-320386.json) · With 317251.0 as the reference, vision SDPA (318967.0) had 4,961 scores outside tolerance and FP32 vision GELU (319739.0) had 3,574. The CUDA 13 run (320386.0) reproduced every baseline score. All four candidates exceeded tolerance at the same 61 positions, including 3 where all four also exceeded tolerance against 316273.0. L2 remains open.'
               if english else '[MiniCPM-V 2.5 分数对照](../support/evidence/minicpmv25-variants-320386.json) · 以 317251.0 为参照，视觉 SDPA（318967.0）有 4,961 项超差，视觉 GELU 使用 FP32 中间计算（319739.0）有 3,574 项超差。CUDA 13 复测（320386.0）与基线分数逐值一致。四组候选共同超差 61 项，其中 3 项对照 316273.0 时四组也都超差。L2 未通过。'), '']
    candidate_link_314744 = f'../support/evidence/cuda-unit-314744{vl_suffix}.md'
    lines += ['<a id="candidate-314744"></a>', '', '### Keye-VL-8B-Preview', '',
              (f'[`test_keye_vl`]({candidate_link_314744}) passed on one RTX 4090 in adapted candidate step 314744.0. Native 314626.0 failed the text assertion. [Native 316921.0](../support/evidence/cuda-unit-316921.json) passed the unchanged first-200-character assertion on one RTX 4090 with the V1 runner, Triton attention and synchronous scheduling. Peak usage was 14880 MiB. Both adapted functional checks passed. [Score captures 317108.0 and 317109.0](../support/evidence/keye-scores-317108.json) matched on all 64 generated tokens. Differences exceeded tolerance from the first step, affecting 4,002,253 of 9,723,904 scores with a maximum absolute error of 0.75. L2 failed. The scoped text test is accepted under v2.'
               if english else f'[`test_keye_vl`]({candidate_link_314744}) 候选修复配置 314744.0 单张 RTX 4090 通过。原生 314626.0 文本断言失败。[原生 316921.0](../support/evidence/cuda-unit-316921.json) 采用 V1、Triton 注意力和同步调度，在单张 RTX 4090 上通过原前 200 字符断言，显存峰值 14880 MiB。双端修复配置功能通过。[分数对照 317108.0 和 317109.0](../support/evidence/keye-scores-317108.json) 的 64 个生成词元均相同。从首步开始超差，9,723,904 个分数中有 4,002,253 个超出阈值，最大绝对差 0.75。L2 未通过，按 v2 验收限定配置文本原例。'), '']
    lines += [('[Vision attention and position embeddings](../support/evidence/keye-vision-319017.json) · Each follow-up used one RTX 4090. In 318992.0 all 9,723,904 scores matched candidate 317109.0. Restoring BF16 position embeddings in 319017.0 also changed FlashAttention dispatch. Across the first 30 steps, 686,838 scores returned within tolerance of native 317108.0 and 750,905 moved outside it. At step 30 token 279 overtook 803 without a tie. L2 failed.'
               if english else '[视觉注意力与位置嵌入](../support/evidence/keye-vision-319017.json) · 两次补测各用一张 RTX 4090。318992.0 的 9,723,904 个分数与候选 317109.0 逐值一致。319017.0 恢复 BF16 位置嵌入后，FlashAttention 的实际调用也随之变化。以原生 317108.0 为准，前 30 步有 686,838 项恢复到阈值内，750,905 项新超差。第 30 步词元 279 超过 803，未出现并列。L2 未通过。'), '']
    candidate_link_314748 = f'../support/evidence/cuda-unit-314748{vl_suffix}.md'
    lines += ['<a id="reward-contract-305037"></a>', '',
              '### Reward model assertions' if english else '### 奖励模型断言', '',
              ('[Upstream fc10c3e](https://github.com/modelscope/ms-swift/commit/fc10c3e077f2619874f6788b7b09e141561fc09e) changed response content from `str(pred)` to `pred`. Four assertions in `test_llm.py` still expect strings at ff512877. '
               '[Eight historical single-GPU steps](../support/evidence/reward-contract-305037.json) show that formatting alone cannot recover the expected scores. No new pass is counted.'
               if english else '[上游 fc10c3e](https://github.com/modelscope/ms-swift/commit/fc10c3e077f2619874f6788b7b09e141561fc09e) 将响应内容从 `str(pred)` 改为 `pred`。固定版 ff512877 的 `test_llm.py` 中四个用例仍要求字符串。'
               '[八个历史单卡步骤](../support/evidence/reward-contract-305037.json)表明，仅转换格式无法恢复实测目标分数。通过计数不变。'), '',
              ('- `test_internlm2_reward` returned 0.489501953125 on native 247787.0. After conversion to strings, native 304488.0 and candidate 305037.0 both missed 0.48681640625 despite identical inputs and masks. With the vectors saved in 248399.0, changing only the order of FP32 additions cannot bridge the 11 FP16 intervals.'
               if english else '- `test_internlm2_reward` 原生 247787.0 得到 0.489501953125。转换为字符串后，原生 304488.0 与候选 305037.0 的输入和掩码一致，仍均未命中 0.48681640625。对 248399.0 保存的向量，仅改变 FP32 加法次序无法弥合 11 个 FP16 表示间隔。'),
              ('- `test_qwen2_5_prm` returned identical lists for both native templates in 278942.0. The last three values differed from the assertion by −0.00390625, +0.00390625 and +0.00390625.'
               if english else '- `test_qwen2_5_prm` 原生 278942.0 的两个模板返回相同列表，后三项与断言的差值为 −0.00390625、+0.00390625、+0.00390625。'),
              ('- `test_skywork_reward` used a historical file with relocated imports in 253652.0. Both values were 0.125 low. Diagnostics 253664.0 and 253805.0 also missed the targets. Neither Skywork nor PRM has a candidate verdict here.'
               if english else '- `test_skywork_reward` 的 253652.0 使用移动了导入位置的历史文件，两项均低 0.125。诊断 253664.0 和 253805.0 也未命中。这里未对 Skywork 或 PRM 的候选端作判定。'),
              ('- `test_qwen2_reward` expects two different strings. The [offline input comparison](../support/evidence/qwen2-reward-inputs.json) '
               'reconstructed 425 tokens for the historical Swift template and 426 for Jinja. '
               'After the [ChatML suffix change](https://github.com/modelscope/ms-swift/commit/0b6aee8639a7438e763912684ec702d41f2bba3f), '
               'both templates on both backends produced the same 426 IDs and attention mask. The last token is a newline. The 72B model was not run.'
               if english else '- `test_qwen2_reward` 要求两个不同的字符串。[离线输入对照](../support/evidence/qwen2-reward-inputs.json) '
               '重建出历史 Swift 模板的 425 个词元和 Jinja 模板的 426 个词元。'
               '[ChatML 结束符变更](https://github.com/modelscope/ms-swift/commit/0b6aee8639a7438e763912684ec702d41f2bba3f)后，'
               '两端两种模板的 426 个词元 ID 和注意力掩码均相同，末位是换行符。未运行 72B 模型。'), '']
    lines += ['<a id="minicpmo-video-314742"></a>', '', '### MiniCPM-o 2.6 · test_minicpmo_2_6_video', '',
              ('[Native 314741.0 and candidate 314742.0](../support/evidence/minicpmo-video-314742.json) each used one RTX 4090 and a 9 GiB weight offload budget. Both failed the original exact-text assertion. '
               'Offline preprocessing matched across 83 prompt tokens, 10 frames and 30 image tiles. The expected text and both replies each re-encoded to 64 tokens. '
               'The native reply first differed at re-encoded token 12 and the candidate at token 21. Both diverged before the length limit. The language attention backends differed, so the cause remains unresolved.'
               if english else '[原生 314741.0 与候选 314742.0](../support/evidence/minicpmo-video-314742.json) 各使用一张 RTX 4090，权重暂存预算为 9 GiB。两端均未通过原文精确匹配断言。'
               '离线预处理的 83 个提示词元、10 帧视频和 30 个图像切片全部一致。期望文本和两份回复重编码后均为 64 个词元。'
               '原生从第 12 个重编码词元、候选从第 21 个开始偏离，均早于长度上限。两端语言注意力后端不同，差异原因仍待定位。'), '']
    lines += ['<a id="candidate-314748"></a>', '', '### MiniCPM-V 2.6', '',
              (f'[`test_minicpmv_2_6`]({candidate_link_314748}) passed on one RTX 4090 in adapted candidate step 314748.0. Native steps 314338.0 and 316492.0 failed the text assertion. Native step 321231.0 passed with MATH vision attention on one RTX 4090. All 64 tokens matched, but 1,362,741 scores exceeded tolerance. The scoped text test is accepted under v2.'
               if english else f'[`test_minicpmv_2_6`]({candidate_link_314748}) 候选修复配置 314748.0 单张 RTX 4090 通过。原生 314338.0 和 316492.0 文本断言失败。原生 321231.0 采用 MATH 视觉注意力后单卡通过。两端 64 个词元相同，1,362,741 个分数超差，按 v2 验收限定配置文本原例。'), '']
    offload_link_315396 = f'../support/evidence/cuda-unit-315396{vl_suffix}.md'
    lines += ['<a id="offload-315396"></a>', '', '### GLM-4V-9B', '',
              (f'[`test_glm4v`]({offload_link_315396}) passed with runtime fixes in 315125.0 and 315396.0, each on one RTX 4090. The first token mismatch in 316066.0 / 315929.0 was at position 51. Numerical L2 failed. The scoped response passed under v2 after checking the corrected input path.'
               if english else f'[`test_glm4v`]({offload_link_315396}) 修复配置功能通过。315125.0 和 315396.0 各用一张 RTX 4090，独立对照 316066.0 / 315929.0 在第 51 个词元首次分歧，数值 L2 未通过。核对修复后的输入路径后，按 v2 验收限定配置的原例回复。'), '']
    lines += [('[Matched V1 reference](../support/evidence/glm4v-v1-319512.json) · Native 319512.0 confirmed the step 51 mismatch. Two candidate tokens tied for the highest score. L2 remains open.'
               if english else '[同配置 V1 对照](../support/evidence/glm4v-v1-319512.json) · 原生 319512.0 与候选仍在第 51 步首次分歧，候选两项最高分并列。L2 未通过。'), '']
    offload_link_315450 = f'../support/evidence/cuda-unit-315450{vl_suffix}.md'
    lines += ['<a id="offload-315450"></a>', '', '### Qwen2.5-Omni', '',
              (f'[`test_qwen2_5_omni`]({offload_link_315450}) passed with runtime fixes in 314248.0 and 315450.0, each on one RTX 4090. The first token mismatch in 316067.0 / 316017.0 was at position 13. Numerical L2 failed. The scoped response passed under v2 after checking the corrected input path.'
               if english else f'[`test_qwen2_5_omni`]({offload_link_315450}) 修复配置功能通过。314248.0 和 315450.0 各用一张 RTX 4090，独立对照 316067.0 / 316017.0 在第 13 个词元首次分歧，数值 L2 未通过。核对修复后的输入路径后，按 v2 验收限定配置的原例回复。'), '']
    lines += [('[Vision SDPA check](../support/evidence/omni-sdpa-319002.json) · Candidate 319002.0 ran on one RTX 4090 with no backend fallback. Both candidates picked token 323 at position 13 where native picked 11. Against 316067.0, scores outside tolerance rose from 1,124,801 to 1,338,765 of 1,976,832. Offline, both processors produced identical BF16 video patches and rotary tables. The projection differed at 6,689 of 13,777,920 values, all within tolerance. This does not explain the CUDA mismatch. L2 remains open.'
               if english else '[视觉 SDPA 对照](../support/evidence/omni-sdpa-319002.json) · 候选 319002.0 使用单张 RTX 4090，零回退。两版候选在第 13 步均选中词元 323，原生选中 11。与 316067.0 比较，1,976,832 个分数中超差数从 1,124,801 增至 1,338,765。离线回放的 BF16 视频图块与旋转编码逐值一致。投影的 13,777,920 项中有 6,689 项不同，均在阈值内，尚无法解释 CUDA 分歧。L2 未通过。'), '']
    lines += [('[Synchronous V1](../support/evidence/omni-v1-319431.json) · Native 319431.0 and candidate 316017.0 first differed at token 27, where two candidate scores tied. L2 remains open.'
               if english else '[同步 V1 对照](../support/evidence/omni-v1-319431.json) · 原生 319431.0 与候选 316017.0 在第 27 个词元首次分歧，候选两项最高分并列。L2 未通过。'), '']
    lines += [('[SDPA comparison](../support/evidence/omni-runtime-320500.json) · Against native 319431.0, candidate 320500.0 first diverged at token 13, choosing 11 when 11 and 323 tied. Through that step, 1,053,611 of 1,976,832 scores exceeded tolerance, up from 1,012,863 for 319002.0. L2 remains open.'
               if english else '[SDPA 分数复核](../support/evidence/omni-runtime-320500.json) · 候选 320500.0 与原生 319431.0 在第 13 步首次分歧。候选的词元 11 和 323 并列最高，最终选中 11。前 13 步共 1,976,832 个分数，超差数从旧候选 319002.0 的 1,012,863 增至 1,053,611。L2 未通过。'), '']
    offload_link_315681 = f'../support/evidence/cuda-unit-315681{vl_suffix}.md'
    lines += ['<a id="offload-315681"></a>', '', '### Qwen2-Audio', '',
              (f'[`test_qwen2_audio`]({offload_link_315681}) passed with runtime fixes in 315541.0 and 315681.0, each on one RTX 4090. In 316111.0 and 316112.0 all 17 tokens through EOS matched, but scores differed. Numerical L2 failed. The scoped response passed under v2.'
               if english else f'[`test_qwen2_audio`]({offload_link_315681}) 修复配置功能通过。315541.0 和 315681.0 各用一张 RTX 4090，独立对照 316111.0 和 316112.0 的 17 个词元一致，分数有差异，数值 L2 未通过。按 v2 验收限定配置的原例回复。'), '']
    lines += [('[Matched V1 comparison](../support/evidence/audio-v1-319426.json) · Native 319426.0 matched all 17 candidate tokens. Of 2,652,544 scores, 1,283,823 exceeded tolerance.'
               if english else '[统一 V1 配置的对照](../support/evidence/audio-v1-319426.json) · 原生 319426.0 与候选的 17 个词元一致，2,652,544 个分数中有 1,283,823 个超差。'), '']
    lines += [('[Candidate 320473.0](../support/evidence/audio-runtime-320473.json) matched all 17 tokens against the same reference. The count outside tolerance fell to 986,040, but maximum absolute error rose to 0.5. L2 remains open.'
               if english else '[候选 320473.0](../support/evidence/audio-runtime-320473.json) 与同一原生参考的 17 个词元一致。超差项降至 986,040，最大绝对误差升至 0.5，L2 仍未通过。'), '']
    offload_link_319377 = f'../support/evidence/cuda-unit-319377{vl_suffix}.md'
    lines += ['<a id="offload-319377"></a>', '', '### Kimi-VL-A3B-Instruct', '',
              (f'[`test_kimi_vl`]({offload_link_319377}) passed with runtime fixes in 315247.0 and 319377.0, each on one RTX 4090. Native 319395.0 and candidate 319392.0 first differed at token 50. With expanded KV, native 319416.0 matched all 64 candidate tokens. L2 failed. The scoped response passed under v2.'
               if english else f'[`test_kimi_vl`]({offload_link_319377}) 修复配置功能通过。315247.0 和 319377.0 各用一张 RTX 4090，原生 319395.0 与候选 319392.0 在第 50 个词元首次分歧。原生 319416.0 同样展开键值后，64 个词元均与候选一致，L2 未通过，按 v2 验收限定配置的原例回复。'), '']
    glm41_link = f'../support/evidence/cuda-unit-320740{vl_suffix}.md'
    lines += ['<a id="offload-320740"></a>', '', '### GLM-4.1V · vLLM', '',
              (f'[`test_glm4_1v`]({glm41_link}) passed in adapted steps 314868.0 and 320740.0 on one RTX 4090 each. Both replies and both position grids matched. The matched V1 comparison failed token-level L2, with the first different choice at step 64. The scoped response passed under v2.'
               if english else f'[`test_glm4_1v`]({glm41_link}) 修复配置 314868.0 与 320740.0 各用一张 RTX 4090 通过，完整回复及两个位置网格一致。统一 V1 后端的逐词元 L2 未通过，首次选词分歧在第 64 步。按 v2 验收限定配置的原例回复。'), '']
    lines += [('[Four candidate configurations](../support/evidence/glm41-variants-321033.json) · All four matched native 320776.0 for 63 tokens, then chose 13 instead of 323. Both scores were within tolerance at step 64, but all four exceeded tolerance at 45,869 common positions in step 1 alone. Baseline 320777.0 had the fewest errors across 64 steps. L2 remains open.'
               if english else '[四组候选分数对照](../support/evidence/glm41-variants-321033.json) · 四组候选的前 63 个词元均与原生 320776.0 一致，第 64 步均选中 13，原生选中 323。该步这两个词元的分数均在容差内，但仅首步就有 45,869 个位置在四组中均超差。64 步合计，基线 320777.0 超差最少。L2 未通过。'), '']
    vl_link = f'../support/evidence/cuda-unit-314030{vl_suffix}.md'
    lines += ['<a id="vl-deploy-314030"></a>', '',
              '### ' + ('Qwen2-VL deployment with fixes' if english else 'Qwen2-VL 部署修复配置'), '',
              (f'[`test_vllm_vlm`]({vl_link}) passed on one RTX 4090 per step (313761.0 and 314030.0). '
               'Streaming diverged at token 7. CUDA v2 counts the scoped interface at L1 only. [Score replay](../support/evidence/qwen2-vl-cache-330175.json) confirmed 736 cached tokens on both backends.'
               if english else f'[`test_vllm_vlm`]({vl_link}) 在 313761.0 和 314030.0 各使用一张 RTX 4090，功能通过。'
               '流式回复从第 7 个词元开始不同。按 CUDA v2 仅计限定接口 L1。[取分复核](../support/evidence/qwen2-vl-cache-330175.json)证实两端均命中 736 个缓存词元。'), '']
    vl_scores = '../support/evidence/qwen2-vl-v2-318315.json'
    lines += [(f'[V2 score comparison]({vl_scores}) reused the native output. Candidate step 318315.0 used one RTX 4090. '
               'All 26 non-streaming tokens matched. Streaming diverged at token 7. Under the same reconstructed noise, '
               'the two leading tokens switched order after sampling because the score gaps (1.125 and 1.250) fell on '
               'opposite sides of 1.146924. Runtime draws were not recorded. Engine initialization took 301.66 s '
               'and the two requests took 5.82 s. L2 remains open.'
               if english else f'[V2 分数复核]({vl_scores}) 复用原生输出。候选 318315.0 使用一张 RTX 4090。'
               '非流式 26 个词元一致，流式第 7 步分歧。离线回放使用相同噪声时，前两名分差 1.125 与 1.250 '
               '分处采样分界 1.146924 两侧，选词随之改变。运行时随机数未采集。引擎初始化耗时 301.66 秒，'
               '两次请求合计 5.82 秒。L2 仍未通过。'), '']
    matched_vl = '../support/evidence/qwen2-vl-v2-319644.json'
    lines += [(f'[Matched V2 settings]({matched_vl}) · Native step 319644.0 reused candidate scores from 318315.0. '
               'Each step used one RTX 4090 with eager execution, Triton text attention and synchronous scheduling. '
               'All 26 non-streaming and 24 streaming tokens matched. Both selected “图片” at streaming step 7. '
               'The top-five sets differed at five of 50 positions. The largest absolute log-probability difference '
               'among 245 shared entries was 0.331790. The original pytest runs were retained. L2 remains open.'
               if english else f'[V2 同配置对照]({matched_vl}) · 原生 319644.0 复用候选 318315.0 的分数。'
               '两端各用一张 RTX 4090，均采用 eager 模式、Triton 语言注意力和同步调度。'
               '非流式 26 个词元和流式 24 个词元全部一致，流式第 7 步都选择“图片”。'
               '50 个位置中有 5 个位置的前五项集合不同，245 个共有项的对数概率最大绝对差为 0.331790。'
               '保留原始 pytest 结果，L2 仍未通过。'), '']
    vl_activation = '../support/evidence/qwen2-vl-quickgelu-319688.json'
    lines += [(f'[QuickGELU precision check]({vl_activation}) · Candidate step 319688.0 used one RTX 4090 '
               'and rounded the vision activation to BF16 only at the output. All 50 generated tokens matched '
               'native step 319644.0. Across 241 top-five entries shared by the three runs, mean absolute '
               'log-probability error was 0.069482 for 318315.0 and 0.087791 for 319688.0. '
               'The earlier candidate remains the reference. L2 remains open.'
               if english else f'[QuickGELU 精度复核]({vl_activation}) · 候选 319688.0 使用一张 RTX 4090，'
               '视觉激活函数仅在输出时舍入到 BF16，50 个生成词元仍与原生 319644.0 相同。'
               '按三次运行前五项中共有的 241 个分数计算，对数概率平均绝对差从 318315.0 的 0.069482 '
               '增至 319688.0 的 0.087791。保留原候选，L2 仍未通过。'), '']
    lines += ['<a id="astra3-repaired-templates"></a>', '',
              '### ' + ('Repaired CUDA templates' if english else 'CUDA 模板修复配置'), '',
              ('These functional checks use separate revisions or runtime profiles and are excluded from pinned counts.'
               if english else '下列功能验收使用独立修复版本或运行配置，固定版统计保持不变。'), '']
    lines += [('[XComposer 2.5 image branch](../support/evidence/xcomposer-image-327213.en.md) · '
               'All 24 tokens matched in 326912.0 and 327213.0. Six tensors were excluded. The original test remains open.'
               if english else '[XComposer 2.5 图像分支](../support/evidence/xcomposer-image-327213.md) · '
               '326912.0 和 327213.0 的 24 个词元相同。该配置排除六项张量，原例仍待验收。'), '']
    lines += [('[Phi-4 Mini comparison](../support/evidence/e-astra3-phi4-mini-20261217.en.md) · '
               'The six Phi-4 shards require 27.3 GiB for weights alone. The two test bodies differ only in model ID. '
               'For test_phi4_mini, PyTorch 247748.0 and Jittor 273882.5 each used one RTX 4090 and passed the '
               'second-turn equality assertion across templates. This L1 result counts once, under test_phi4_mini. '
               'The original test_phi4 remains open.'
               if english else '[Phi-4 Mini 对照](../support/evidence/e-astra3-phi4-mini-20261217.md) · '
               'Phi-4 的六个分片仅权重就需 27.3 GiB。两项测试的函数体仅模型 ID 不同。'
               'test_phi4_mini 的 PyTorch 247748.0 和 Jittor 273882.5 各用一张 RTX 4090，均通过两种模板第二轮回复相等的断言。'
               '这份 L1 结果仅在 test_phi4_mini 下计一次，原版 test_phi4 仍待验收。'), '']
    lines += [('[Mistral 7B template comparison](../support/evidence/mistral-7b-328591.json) · '
               'For test_mistral_small, PyTorch 328571.0 and Jittor 328591.0 each used one RTX 4090 with Mistral-7B-Instruct-v0.3 in BF16 and the mistral_nemo template. '
               'Swift and Jinja produced identical tokens in both turns on both backends. Jittor recorded zero fallbacks. '
               'The earlier 7B run 327266.0 failed with the llama template. The original 24B case remains open.'
               if english else '[Mistral 7B 模板对照](../support/evidence/mistral-7b-328591.json) · '
               'test_mistral_small 的 PyTorch 328571.0 和 Jittor 328591.0 各使用一张 RTX 4090、BF16 的 Mistral-7B-Instruct-v0.3 和 mistral_nemo 模板。'
               '两端的 Swift 与 Jinja 在两轮中生成的词元均一致，Jittor 零回退。'
               '此前使用 llama 模板的 7B 作业 327266.0 失败。原版 24B 仍待验收。'), '']
    lines += [('[TeleChat-7B resource substitute](../support/evidence/telechat-7b-328349.json) · '
               'In test_telechat, PyTorch 328343.0 and Jittor 328349.0 each used one RTX 4090 with FP16 weights. '
               'Both matched the required 207-character answer exactly. Jittor recorded zero fallbacks. The 12B case remains open.'
               if english else '[TeleChat-7B 资源替代](../support/evidence/telechat-7b-328349.json) · '
               'test_telechat 的 PyTorch 328343.0 和 Jittor 328349.0 各使用一张 RTX 4090 和 FP16 权重，'
               '两端均逐字匹配原断言的 207 个字符。Jittor 回退计数为零，12B 原例仍待验收。'), '']
    lines += [('[Qwen tool calls and Kimi-Dev template controls](../support/evidence/template-controls-327676.en.md) · '
               'Tool arguments matched. The Coder replies differed in humidity detail. All three original cases remain open.'
               if english else '[Qwen 工具调用与 Kimi-Dev 模板替代对照](../support/evidence/template-controls-327676.md) · '
               '两端工具参数一致，Coder 回复在湿度细节上有差异。三项原例仍待验收。'), '']
    lines += ['<a id="qwen38-vision-328692"></a>', '',
              ('[Qwen3.8 vision templates with 0.8B weights](../support/evidence/qwen38-vision-328692.json) · Native 328192.0 and candidate 328692.0 each used one RTX 4090. Swift and Jinja replies matched within each backend. All four replies identified the cat, but wording differed across backends. The candidate used local shared reductions in normalization and linear attention with zero backend fallbacks. The original 27B test remains open.'
               if english else '[Qwen3.8 视觉模板与 0.8B 替代权重](../support/evidence/qwen38-vision-328692.json) · 原生 328192.0 与候选 328692.0 各用一张 RTX 4090。两端各自的 Swift 与 Jinja 回答一致，四次均识别出猫，跨端措辞不同。候选在归一化和线性注意力中局部使用共享内存归约，后端回退为零。27B 原例仍待验收。'), '']
    lines += [('[Qwen3.8 text templates with 0.8B weights](../support/evidence/qwen38-text-327178.en.md) · '
               'Both backends matched all three effort encodings and the arithmetic reply. Both 27B tests remain open.'
               if english else '[Qwen3.8 文本模板与 0.8B 替代权重](../support/evidence/qwen38-text-327178.md) · '
               '两端三档推理强度编码和加法回复一致。两项 27B 原例仍待验收。'), '']
    lines += [('[MedGemma 4B substitution](../support/evidence/medgemma-4b-327205.en.md) · '
               'All four replies matched across both templates and backends. The 27B text test remains open.'
               if english else '[MedGemma 4B 替代](../support/evidence/medgemma-4b-327205.md) · '
               '两端两套模板的四份回复一致。27B 文本原例仍待验收。'), '']
    lines += [('[Intern-S1-mini video](../support/evidence/a-interns1-20261219.en.md) · Native 276914.0 and Jittor 278029.0 both described the seated baby and book and passed the default/HF prefix assertion. Synchronous CUDA L1 only. The separate logits comparison failed.'
               if english else '[Intern-S1-mini 视频](../support/evidence/a-interns1-20261219.md) · 原生 276914.0 与 Jittor 278029.0 均描述了坐着的婴儿和书，默认回复与 HF 前缀的原断言通过。仅计同步 CUDA L1。另测的 logits 对照未通过。'), '']
    lines += [('[mPLUG-Owl2.1](../support/evidence/cuda-unit-329732.en.md) · Native 329591.0 and Jittor 329732.0 identified the kitten with the same 13-token answer. CUDA L1.'
               if english else '[mPLUG-Owl2.1](../support/evidence/cuda-unit-329732.md) · 原生 329591.0 和 Jittor 329732.0 均识别出小猫，13 个词元的回答一致。CUDA L1。'), '']
    lines += [('[Step3-VL-10B](../support/evidence/cuda-unit-328676.en.md) · Native 328375.0 and Jittor 328676.0 produced identical 128-token descriptions with both templates after BF16 loading was corrected. L1 only.'
               if english else '[Step3-VL-10B](../support/evidence/cuda-unit-328676.md) · 修正 BF16 加载后，原生 328375.0 与 Jittor 328676.0 的两套模板均生成相同的 128 词元描述。仅计 L1。'), '']
    lines += [('[Llama 3.2 Vision 11B](../support/evidence/cuda-unit-327488.en.md) · '
               'Native 327454.0 and Jittor 327488.0 returned the same kitten description with Swift and Jinja. '
               'The first-turn greetings differed across backends. L1 only.'
               if english else '[Llama 3.2 Vision 11B](../support/evidence/cuda-unit-327488.md) · '
               '原生 327454.0 与 Jittor 327488.0 的 Swift 和 Jinja 图像回复均为“这是一只小猫。”。首轮问候措辞跨端有差异。仅计 L1。'), '']
    lines += [('[Ovis 1.6 Gemma2](../support/evidence/cuda-unit-327207.en.md) · '
               'Swift and Jinja agreed within each backend. Native 318115.0 and Jittor 327207.0 generated 49 and 44 tokens in their image replies respectively. L1 only.'
               if english else '[Ovis 1.6 Gemma2](../support/evidence/cuda-unit-327207.md) · '
               '两端各自的 Swift 和 Jinja 回答一致。带图回答原生 318115.0 生成 49 个词元，Jittor 327207.0 生成 44 个。仅计 L1。'), '']
    lines += [('[Vision template token comparison](../support/evidence/vision-template-ids-20261229.en.md) · All recorded input IDs matched. Generated IDs matched in 46 of 64 sequences across 34 tests. No additional L2 credit.'
               if english else '[视觉模板词元对照](../support/evidence/vision-template-ids-20261229.md) · 34 个用例的已记录输入 ID 均一致，64 组生成序列有 46 组一致。未增加 L2 通过数。'), '']
    lines += [('[Qwen3-VL-4B image decoding](../support/evidence/qwen3-vl-decode-20261230.json) · '
               'Offline reconstruction matched all 590 prompt IDs and 3,538,944 image values. Both configurations selected greedy decoding. '
               'The original Swift and Jinja traces diverged at token 4 across backends (31619 vs 3265). Numerical acceptance remains open.'
               if english else '[Qwen3-VL-4B 图片解码](../support/evidence/qwen3-vl-decode-20261230.json) · '
               '离线重建的 590 个提示 ID 和 3,538,944 个图像值均一致，两端均选择贪心解码。历史 Swift 和 Jinja 记录中，'
               '原生与 Jittor 在第 4 个词元分叉（31619 与 3265）。数值验收仍待完成。'), '']
    lines += [('[Device and loading review](../support/evidence/vision-template-devices-20261230.json) · All 68 Steps used one RTX 4090 each. '
               'Across 65 Steps, 11,552 memory samples matched the assigned devices and recorded peaks. Three Steps reported runtime peaks only. '
               'Both backends reported newly initialized rotary frequencies in all 32 DocOwl2 layers and vision position IDs in DeepSeek-OCR and Unlimited-OCR. '
               'These warnings do not establish the loaded values. Both DotsOCR logs warned about sliding window support in SDPA.'
               if english else '[设备和加载记录复核](../support/evidence/vision-template-devices-20261230.json) · 68 个 Step 各用一张 RTX 4090。'
               '65 个 Step 的 11,552 条显存采样与分配设备及记录峰值一致，另 3 个 Step 仅核对运行时峰值。'
               '两端日志均提示 DocOwl2 全部 32 层的旋转频率、DeepSeek-OCR 和 Unlimited-OCR 的视觉位置 ID 由加载器初始化，仍需核对加载后的值。'
               'DotsOCR 两端均提示 SDPA 对滑动窗口的支持受限。'), '']
    lines += [('[DeepSeek-VL2 Tiny](../support/evidence/cuda-unit-304709.en.md) · '
               'Native step 318896.0 and Jittor step 304709.0 passed the full response assertion on one RTX 4090 each. The caption test is accepted under v2. Token scores remain unverified.'
               if english else '[DeepSeek-VL2 Tiny](../support/evidence/cuda-unit-304709.md) · '
               '原生 318896.0 与 Jittor 304709.0 各用一张 RTX 4090 通过原全文断言，按 v2 验收图片描述。逐词元分数仍待验证。'), '']
    lines += [('[DeepSeek-OCR comparison](../support/evidence/cuda-unit-300951.en.md) · '
               'Native step 318831.0 and Jittor step 300951.0 each passed on one RTX 4090. The test prints the reply. '
               'The first difference between the native IDs and the re-encoded Jittor reply appeared at token 21. Only the print test counts under v2.'
               if english else '[DeepSeek-OCR 对照](../support/evidence/cuda-unit-300951.md) · '
               '原生 318831.0 与 Jittor 300951.0 各在单张 RTX 4090 上通过。原例只打印回复。'
               '原生 ID 与 Jittor 回复重编码的首处差异在第 21 个词元，按 v2 仅验收打印用例。'), '']
    lines += [('[dots.ocr and Qwen3-VL-4B](../support/evidence/vision-offline-weights-20261230.json) · Both offline loads matched all 643 and 713 parameter tensors in the respective archives. Each model had a one-ULP difference in one rotary frequency. Historical CUDA outputs first differed at tokens 1 and 4, respectively. The cause remains open.'
               if english else '[dots.ocr 与 Qwen3-VL-4B](../support/evidence/vision-offline-weights-20261230.json) · 离线加载后，两端分别与归档中的 643 和 713 个参数张量全部一致。每个模型各有一项旋转频率相差 1 ULP。历史 CUDA 输出分别从第 1 和第 4 个词元开始分叉，原因尚未确定。'), '']
    lines += [('[Ovis2 visual head](../support/evidence/ovis2-head-319031.json) · In 319031.0, a separate normalization kernel on one RTX 4090 matched all 2,621,240 values in 40 saved rows using device rsqrtf. The FP64 inverse square root variant differed at 11 values. The full softmax remains open.'
               if english else '[Ovis2 视觉头](../support/evidence/ovis2-head-319031.json) · 319031.0 在一张 RTX 4090 上验证独立归一化算子。使用设备 rsqrtf 时，保存的 40 行共 2,621,240 个值全等，改用 FP64 倒根时有 11 项不同。全量 softmax 尚未对齐。'), '']
    lines += [('[MiniCPM-o video template](../support/evidence/minicpmo-template-prefix-314041.json) · Both native templates agreed in 313971.0 but failed the exact-text assertion. At token 65, probe 314041.0 scored the observed token 89 and the expected token 88.5. SDPA and eager attention differed on 67,034 of 100,352 values with identical Q/K/V inputs. The cause of the text mismatch remains open.'
               if english else '[MiniCPM-o 视频模板](../support/evidence/minicpmo-template-prefix-314041.json) · 313971.0 的两套原生模板回复相同，未通过原文精确匹配断言。314041.0 在第 65 个词元测得实际词元得分 89，预期词元得分 88.5。相同 Q/K/V 下，SDPA 和 eager 注意力的 100,352 个值中有 67,034 个不同，尚不能据此判定文本分叉原因。'), '']
    lines += [('[GLM-4.1V template inputs](../support/evidence/glm41v-template-inputs-20261230.json) · The original resize differed on 2,013,898 of 8,128,512 values. With isolated uint8 antialiasing and per-axis rounding, both Swift and Jinja matched the native pixel values, 1,747 IDs, masks, positions and grids offline. CUDA remains unverified.'
               if english else '[GLM-4.1V 模板输入](../support/evidence/glm41v-template-inputs-20261230.json) · 原始缩放结果有 2,013,898 / 8,128,512 个值不同。隔离配置采用 uint8 抗锯齿缩放并逐轴取整后，Swift 和 Jinja 两套模板的全部像素、1,747 个 ID、掩码、位置和网格均与原生离线结果一致。尚未验证 CUDA 对齐。'), '']
    lines += [('[Offline position checks](../support/evidence/vision-position-controls-20261230.json) · '
               'For each of DeepSeek-OCR and Unlimited-OCR, both loaders agreed on 2,710 parameters, 13 buffers and all 257 position IDs. '
               'Local position interpolation still differed at 385 and 346 values respectively. An independent calculation reproduced the native tables. '
               'In the isolated DocOwl2 rotary module, 10 of 511,744 FP16 prompt values differed on pages 1 and 3. '
               'All 44 rows added beyond position 2,047 matched. These checks establish no CUDA score parity.'
               if english else '[离线位置对照](../support/evidence/vision-position-controls-20261230.json) · '
               'DeepSeek-OCR 和 Unlimited-OCR 各自的 2,710 个参数、13 个缓冲区及 257 个位置 ID 在两端加载后均一致。'
               '局部位置插值仍分别有 385 和 346 个值不同，独立计算复现了原生位置表。'
               '单独运行 DocOwl2 旋转模块时，第二轮提示的 511,744 个 FP16 值中有 10 个不同，涉及第 1、3 页。'
               '下标 2,047 之后新增的 44 行全部一致。CUDA 分数仍待核对。'), '']
    lines += [('[Embedding checks](../support/evidence/vision-template-lookups-20261230.json) · For GLM-OCR, PaddleOCR-VL-1.5 and PaliGemma2, '
               'checkpoint rows selected by the recorded tokens reproduced all 30 sampled native CUDA embedding hashes. '
               'PaddleOCR-VL-1.5 processed the full prefix at each sample. The other two models used a single token after prefill. '
               'All 1,845 named parameter tensors matched across offline loads. PaliGemma2 rotary frequencies differed, '
               'but BF16 sine and cosine values matched at all 1,028 prompt positions. Jittor CUDA logits remain unverified.'
               if english else '[词嵌入核对](../support/evidence/vision-template-lookups-20261230.json) · GLM-OCR、PaddleOCR-VL-1.5 和 PaliGemma2 '
               '按记录的词元读取原权重，复现了原生 CUDA 的全部 30 个采样点的词嵌入摘要。'
               'PaddleOCR-VL-1.5 每次处理完整前缀，另两项在预填充后的采样点只处理一个词元。'
               '双端离线加载的 1,845 个具名参数张量一致。PaliGemma2 旋转频率存在差异，'
               '但 1,028 个提示位置的 BF16 正余弦值均一致。仍需核对 Jittor CUDA 的 logits。'), '']
    lines += [('| Model and evidence | Official test | CUDA Step | Functional check | Numerical check L2 (native → Jittor) |' if english else
               '| 模型与证据 | 官方用例 | CUDA Step | 功能验收 | 数值对照 L2（原生 → Jittor） |'), '|---|---|---|---|---|']
    suffix = '.en' if english else ''
    passed = 'Passed' if english else '通过'
    paired_steps = repaired_l2_steps(lock)
    for model, test, step, stem in repaired_templates(lock):
        result = '—'
        if stem in paired_steps:
            native, candidate = paired_steps[stem]
            result = f'{passed} · `{native}` → `{candidate}`'

        functional = passed
        lines.append(f'| [{model}](../support/evidence/{stem}{suffix}.md) | `{test}` | `{step}` | {functional} | {result} |')
    lines += ['', ('A dash means no L2 pass is recorded for this profile. Only the successful native phase of 269091.0 is reused. Its job failed on an earlier candidate.'
                   if english else '破折号表示此配置未登记 L2 通过。269091.0 仅复用成功的原生阶段，旧候选失败导致该作业整体失败。')]
    lines += ['', ('Each step used one RTX 4090 with zero fallbacks. Janus-Pro-1B checks interactive image input only. Image generation and answer correctness remain unverified. These checks do not establish numerical or performance parity.'
                  if english else '每项使用 1 张 RTX 4090，回退次数均为 0。Janus-Pro-1B 仅验证图文交互完成，未验证文生图或答案正确性。未据此认定数值或性能对齐。')]
    lines += ['', ('[Video and audio diagnostics](../support/evidence/a-video-audio-boundaries-20261222.md) matched all 27 Keye-VL 1.5 encoder layers. The first generated token mismatch was at position 60. After the frame 0 pre_norm mismatch on 287350.0, step 290185.0 matched all 19 frame normalizations. The first projection differed there. A [cuBLASLt 13.1.0 replay](../support/evidence/a-keye-projection-20261223.md) matched all 78 video observations on 290390.0. Step 292315.0 matched all 106 observations from pixels through projection on one GPU. The two-GPU model still diverged. Gemma3n step 287341.0 matched all 28 first-block observations with explicit transposed input storage for the projection. Step 291324.0 reproduced 109,359 projection differences by changing only the convolution output layout. Step 291820.0 matched all 28 observations using the original Gemma3n block and its unmodified projection. Step 292623.0 matched all 28 observations in the second audio block. Both L2 checks remain open.'
                  if english else '[视频与音频分段验证](../support/evidence/a-video-audio-boundaries-20261222.md) 中，Keye-VL 1.5 编码器 27 层均一致，生成的第 60 个词元首次不同。287350.0 在第 0 帧 pre_norm 首次出现差异。290185.0 的 19 帧归一化均已一致，首差移至第一个线性投影。290390.0 使用 [cuBLASLt 13.1.0 回放](../support/evidence/a-keye-projection-20261223.md)，视频投影全程 78 处观测均一致。292315.0 单卡从像素到投影的 106 处观测均匹配分段归档，双卡整模型仍有差异。Gemma3n 的 287341.0 在投影时显式使用转置存储的输入，首块 28 处观测均一致。291324.0 只改变卷积输出布局就复现了 109359 个投影差值。291820.0 保留 Gemma3n 原始音频块和投影调用，28 处观测均与原生一致。292623.0 第二个音频块的 28 处观测也全部一致。两项 L2 仍待验证。')]
    lines += ['', ('Gemma3n passed with read-only layer capture enabled. The earlier run without layer capture failed the prefix assertion.'
                  if english else 'Gemma3n 在启用只读逐层采集时通过。此前未采集逐层数值的运行未通过前缀断言。')]
    lines += ['', ('[MiniCPM-V 4.6](../support/evidence/f-astra2-minicpmv46-l2-20261223.en.md) passed configured CUDA L2 in 281061.0 and 291034.0. After adjusting single-row RMSNorm, both templates matched all 128 generated IDs and all 63,512,064 scores combined. Same-GPU latency ratios of 3.590 / 3.941 for Swift and Jinja in 291215 exceeded the 3× L4 limit. With a persistent resize worker, [same-GPU L4](../support/evidence/f-astra2-minicpmv46-l4-20261223.en.md) passed in 291439.0 and 291439.1.'
                   if english else '[MiniCPM-V 4.6](../support/evidence/f-astra2-minicpmv46-l2-20261223.md) 在 281061.0 和 291034.0 通过限定配置 CUDA L2。调整单行 RMSNorm 后，两个模板各 128 个生成词元和合计 63,512,064 个分数全部一致。291215 同卡测量中 Swift 和 Jinja 的耗时比分别为 3.590 / 3.941，超过 L4 的 3 倍上限。复用缩放进程后，291439.0 和 291439.1 通过[同卡 L4](../support/evidence/f-astra2-minicpmv46-l4-20261223.md)。')]
    lines += ['', ('[InternVL2-2B](../support/evidence/g-astra2-internvl2-20261218.en.md) and [InternVL2.5-4B](../support/evidence/g-astra2-internvl25-4b-20261219.en.md) passed CUDA L2 for one Swift image request each. With isolated FP16 LayerNorm at width 4096, all 6,015,945 and 9,555,462 generation scores matched in 287339.0 and 287340.0 respectively.'
                   if english else '[InternVL2-2B](../support/evidence/g-astra2-internvl2-20261218.md) 和 [InternVL2.5-4B](../support/evidence/g-astra2-internvl25-4b-20261219.md) 分别通过 Swift 单图请求的 CUDA L2。隔离配置对宽度 4096 的 FP16 输入使用 Welford LayerNorm 后，287339.0 和 287340.0 的 6,015,945 和 9,555,462 个生成分数分别逐值一致。')]
    lines += ['', ('[XComposer2.5 vision loading](../support/evidence/xcomposer-vision-loading-311375.json) · Both one-GPU runs failed before generation. Native 311375.0 failed the state finiteness check and Jittor 311376.0 lacked meta loading for the CLIP checkpoint. '
                   'The main weights cover 389 of 391 CLIP entries. The two remaining layer norm tensors contain 1,269 infinities in the original file. A separate offline Transformers 4.56.2 reproducer left both tensors uninitialized. The native CUDA log did not identify the failing tensor. No pass credit.'
                   if english else '[XComposer2.5 视觉模型加载](../support/evidence/xcomposer-vision-loading-311375.json) · 两次单卡作业均在生成前失败。原生 311375.0 未通过状态有限性检查，候选 311376.0 缺少 CLIP 权重的 meta 加载支持。'
                   '主权重覆盖 CLIP 的 391 项中的 389 项。余下两个归一化张量在原文件中含 1,269 个无穷值。另用 Transformers 4.56.2 离线缩小复现时，这两个张量未完成初始化。原生 CUDA 日志未指明失败张量，不计通过。')]
    lines += ['', ('[UI-TARS inputs and rotary embeddings](../support/evidence/ui-tars-input-rotary-20261230.json) · Swift and Jinja reproduced the 1,513 prompt IDs from 275432.0 and 275619.0. Both backends matched on six input fields. For the prompt and 74 projected decode positions, all 406,272 selected BF16 sine and cosine values matched offline. In FP32, 19,848 differed. All four archived replies decoded to the logged text. Each ended with EOS at token 75 and requested a click at (246, 113). No GUI action was executed. CUDA score parity remains unverified.'
                   if english else '[UI-TARS 输入和旋转位置编码](../support/evidence/ui-tars-input-rotary-20261230.json) · Swift 和 Jinja 均复现了 275432.0 和 275619.0 的 1,513 个提示词元，双端六项输入一致。对提示及推算的后续 74 个解码位置，按模型分段选取的 406,272 个 BF16 正余弦值离线比对全部一致，FP32 有 19,848 项不同。四份归档回复解码后均与原日志全文相同，第 75 个词元为结束符，动作均为点击 (246, 113)。未执行界面操作，CUDA 分数仍待核对。')]
    lines += ['', ('[Llama 3.2 prompt comparison](../support/evidence/cuda-unit-311527.en.md) · CUDA v2 accepts template equality within each recorded engine. The first prompt changed by one date token between 311348.0 and 311527.0. Within 311348.0, repeating position 38 changed 48 of 49 tensor digests with identical token and KV slots. Native prompt IDs remain unavailable.'
                   if english else '[Llama 3.2 提示对照](../support/evidence/cuda-unit-311527.md) · CUDA v2 按各端模板相等验收。311348.0 与 311527.0 的首轮输入相差一个日期词元。在 311348.0 内，相同词元和 KV 槽重复计算位置 38 时，49 处张量摘要中有 48 处改变。原生提示 ID 未留存。')]
    lines += ['', ('[PaliGemma and Keye-VL-1.5 offline checks](../support/evidence/vision-offline-checks-276321.json) · Both PaliGemma processors matched on 260 input IDs, token types, masks and 150,528 FP32 image values. The six archived tokens from 276173.0 and 276321.0 decoded to the expected cat box. All 854 Keye-VL-1.5 checkpoint tensors were finite. Neither check measured CUDA model state.'
                   if english else '[PaliGemma 和 Keye-VL-1.5 离线核验](../support/evidence/vision-offline-checks-276321.json) · PaliGemma 双端的 260 个输入词元、词元类型、掩码和 150,528 个 FP32 图像值一致。276173.0 和 276321.0 归档的 6 个生成词元均解码为预期的猫检测框。Keye-VL-1.5 的 854 个权重张量均为有限值。两项核验均未测量 CUDA 实载状态。')]
    lines += ['', ('[Keye-VL-1.5 inputs](../support/evidence/keye15-template-inputs-20261230.json) · Both backends reproduced the 754 prompt IDs from 276045.0 and 278096.0 with the original loader. The mask, grid and 1,714,608 FP32 image values matched offline. This check stops before the archived attention change takes effect.'
                   if english else '[Keye-VL-1.5 输入](../support/evidence/keye15-template-inputs-20261230.json) · 双端使用原加载器复现了 276045.0 和 278096.0 的 754 个提示词元。掩码、图像网格和 1,714,608 个 FP32 图像值离线比对一致。核验止于历史配置修改视觉注意力之前。')]
    lines += ['', ('[InternVL2.5 MPO inputs](../support/evidence/mpo1b-template-inputs-20261230.json) · Mapping the old model name to `internvl_chat` for the 1B image model reproduced both prompts from 274612.0 and 279267.0 offline. Both masks and all 3,010,560 image values matched after conversion to FP32. Neither input check changes CUDA counts.'
                   if english else '[InternVL2.5 MPO 输入](../support/evidence/mpo1b-template-inputs-20261230.json) · 仅在 1B 图片模型上将旧类型名映射到 `internvl_chat`，双端离线复现了 274612.0 和 279267.0 的两组提示。两个掩码一致，3,010,560 个图像值转为 FP32 后逐项一致。两项输入核验均不改变 CUDA 计数。')]
    lines += ['', '<a id="mpo-image-audit-279267"></a>', '', '`274612.0` → `279267.0`', '',
              ('[InternVL2.5 MPO image L2](../support/evidence/f-astra3-internvl25-mpo-image-profile-20261219.en.md) '
               'passed for the repaired image configuration. Both runs archived the exact upstream test file and '
               'passed 25 input checks, including the model type alias fix. Only the Jittor run retained its step script. '
               'The full Swift source tree remains unverified against the pinned version. The [archive review](../support/evidence/mpo-image-audit-279267.json) '
               'verified both original assertions, 637 parameters and 362 arrays per backend. All values in the arrays '
               'were finite and matched byte for byte, including 10,162,158 logits over 67 steps. Both decoded replies matched the assertions. At image step 28, '
               'token 100137 and EOS tied at 23.125. Both engines chose 100137 and stopped at step 38, '
               'when EOS led by 3.875. Training and '
               'performance do not apply to this inference check. No speed claim or change to pinned totals.'
               if english else '[InternVL2.5 MPO 图像修复配置通过 L2](../support/evidence/f-astra3-internvl25-mpo-image-profile-20261219.md)。'
               '两端归档的测试文件均与上游原件一致，包含模型类型别名修复的 25 项输入校验均通过。'
               '仅 Jittor 运行目录保留了步骤脚本，尚无法确认整个 Swift 源码目录与固定版一致。'
               '[原件复核](../support/evidence/mpo-image-audit-279267.json)确认两端均通过两条原断言，637 个参数与原权重一致。'
               '两端各 362 个数组的值全部有限且逐字节一致，含 67 步共 10,162,158 个分数。'
               '两段回复独立解码后均符合原断言。图片第 28 步词元 100137 与结束符同为 23.125 分，两端均选 100137。'
               '第 38 步结束符领先 3.875 分，两端均停止。'
               '本例仅验证推理，训练和性能不适用，未声明加速。固定版统计不变。')]
    lines += ['', (f'[Mini-InternVL 4B Phi-3](../support/evidence/phi3-eager-v2-279445{vl_suffix}.md) · '
                   + ('CUDA v2 accepts the eager configuration. Only the native phase of the failed job was reused. '
                      if english else 'CUDA v2 验收 eager 配置，仅复用失败作业中成功的原生阶段。')
                   + '`269091.0` → `279445.0` · [315743.0 / 315743.1](../support/evidence/phi3-buffers-315743.json)')]
    lines += ['', '<a id="ocr-aligner-review"></a>', '',
              ('[Archived OCR arrays](../support/evidence/ocr-archive.json) contain 74,150,400 GOT-OCR and '
               '79,049,728 OvisOCR2 values per backend. All were finite and byte-identical. '
               '[Model state checks](../support/evidence/ocr-load-315536.json) matched all 471 parameters and 2 buffers '
               'for GOT-OCR (315536.0 / 315536.1) and 473 parameters and 3 buffers for OvisOCR2 (315538.0 / 315538.1). '
               'Each pair used one RTX 4090 on cscg-qh04 with Transformers 5.13.0. Names, types, shapes and SHA-256 '
               'digests of finite FP32 values matched. Jittor reported zero fallbacks. These load-only checks supplement '
               'the repaired profiles. The pinned configuration totals are unchanged.'
               if english else '[原始 OCR 数组复核](../support/evidence/ocr-archive.json)覆盖每端 GOT-OCR 的 74,150,400 个值和 '
               'OvisOCR2 的 79,049,728 个值，全部有限且逐字节相同。'
               '[模型加载对照](../support/evidence/ocr-load-315536.json)核对了 GOT-OCR 的 471 个参数和 2 个缓冲区'
               '（315536.0 / 315536.1），以及 OvisOCR2 的 473 个参数和 3 个缓冲区（315538.0 / 315538.1）。'
               '每对步骤在 cscg-qh04 的同一张 RTX 4090 上使用 Transformers 5.13.0。'
               '名称、类型、形状和转为 FP32 后的 SHA-256 摘要全部一致，数值均有限，Jittor 零回退。'
               '本次仅补修复配置的加载证据，固定配置验收数不变。'), '',
              ('[Streaming SFT probe 316524.0](../support/evidence/stream-prefix-316524.json) reused the step-16 Jittor adapter on one RTX 4090. '
               'The first 32 generated tokens contained no stop. The probe failed its all-BF16 storage check. '
               'All 21,504 sampled Q/V values matched an independent FP32 merge and matched the loaded weights after BF16 rounding. '
               'The full generation remains unverified.'
               if english else '[流式 SFT 短前缀对照 316524.0](../support/evidence/stream-prefix-316524.json)在单张 RTX 4090 上复用 Jittor 第 16 步适配器。'
               '前 32 个词元均未触发停止条件，探针要求全部抽样权重以 BF16 存储的检查失败。'
               '独立复算 FP32 合并结果，Q/V 抽样 21,504 项均与文件一致，按 BF16 取整后也均与加载值一致。完整生成尚未通过。'), '',
              ('[Streaming training inputs](../support/evidence/stream-training-inputs-314485.json) were reconstructed offline with native Transformers 4.56.2 and 5.13.0 and Jittor with 5.13.0. '
               'All three runs encoded the same first 128 examples, all from Alpaca. The loader opened 1,000 COCO images during preprocessing. None appeared in these examples. '
               'The first row matched both training logs. With 989 supervised tokens in the reconstructed first step, the logged accuracies correspond to 674 correct tokens on native and 40 on Jittor. '
               'The gap predates adapter merging. Historical logs do not establish the identity of every row. Both original Slurm failures remain recorded.'
               if english else '[流式训练输入复核](../support/evidence/stream-training-inputs-314485.json)使用原生 Transformers 4.56.2、5.13.0 及 Jittor 配合 5.13.0 离线重建。'
               '三路前 128 条输入和标签均相同，全部来自 Alpaca。加载器预处理时读取了 1,000 张 COCO 图片，这 128 条样本中没有图片。'
               '首行与两份训练日志匹配。按重建首步的 989 个有效标签折算，原生日志对应 674 个预测正确，Jittor 对应 40 个。'
               '准确率在适配器合并前已出现差距。历史日志不足以逐条核实实际训练顺序，两次 Slurm 失败状态均保留。'), '',
              ('[Steps 316775.0 and 316780.0](../support/evidence/stream-first-316780.json) reused the respective step-16 checkpoints. '
               'All five input fields matched. Token embeddings matched after FP32 conversion. The first recorded output to differ in value was the visual patch projection. '
               'All three Jittor rotary frequency buffers were zero. Native IDs 32 and 785 tied at 20.25. Jittor ranked ID 151644 first. '
               'This comparison stopped before sampling and does not establish the cause of the divergence.'
               if english else '[316775.0 与 316780.0](../support/evidence/stream-first-316780.json)分别复用两端第 16 步检查点。'
               '五项输入一致，词嵌入转 FP32 后相同。首个已记录的数值差异出现在视觉图块投影。'
               'Jittor 的三个旋转频率缓冲区均为零。原生词元 32 和 785 同为 20.25 分，Jittor 首位为 151644。'
               '本次只读对照在采样前结束，尚未确定分叉原因。'), '',
              ('[Offline patch projection](../support/evidence/stream-patch-order-316780.json) reproduced the Jittor digest for all 1,766,400 outputs '
               'using the original weights and FP32 fused multiply-add in channel, depth, height and width order. '
               'Neither accumulation order tested with BF16 inputs reproduced the native digest. Generation remains unresolved.'
               if english else '[离线图块投影复算](../support/evidence/stream-patch-order-316780.json)使用原权重，按通道、深度、高度、宽度顺序执行 FP32 融合乘加，'
               '全部 1,766,400 个输出的摘要与 Jittor 一致。换用 BF16 输入后，两种累加顺序都未复现原生摘要。生成差异仍待解决。'), '',
              ('[Qwen2-VL checkpoint checks](../support/evidence/qwen2-vl-base-checks-20261230.json) · '
               'All 730 initial Full Aligner parameter hashes matched the five source shards after FP32 conversion. '
               'Before image insertion, both streaming runs reproduced all 1,336,832 embedding values selected by the 373 prompt IDs. '
               'The six saved embedding and output-head rows from failed step 316524.0 also matched the source. '
               'These samples do not verify the full merged model.'
               if english else '[Qwen2-VL 权重对照](../support/evidence/qwen2-vl-base-checks-20261230.json) · '
               'Full Aligner 的 730 个初始参数转为 FP32 后，摘要均与五个原始分片匹配。'
               '插入图像前，两端流式推理的 373 个提示 ID 对应的 1,336,832 个嵌入值均与原表一致。'
               '失败步骤 316524.0 留下的词嵌入与输出头共 6 行样本也与原权重一致，尚未核对完整合并模型。'), '',
              ('[Step-16 LoRA updates](../support/evidence/stream-adapter-comparison-20261230.json) differed in all 196 language projections. '
               'The Frobenius norm of the difference divided by the native update norm was 1.490. This comparison covers only the adapter updates. '
               'Neither adapter targeted the visual projection. In the merged Jittor checkpoint, 131 visual parameters stored in FP32 matched the '
               'names of the Full Aligner precision differences. All three corrected frequency buffers from Full Aligner step 317239.0 matched '
               'the native streaming hashes. The effect on streaming inference remains unverified.'
               if english else '[第 16 步的 LoRA 更新](../support/evidence/stream-adapter-comparison-20261230.json)在 196 个语言投影上均有差异。'
               '差值的 Frobenius 范数与原生更新范数之比为 1.490，该比值仅衡量适配器更新。两端适配器均未修改视觉投影。'
               'Jittor 合并文件中以 FP32 保存的 131 个视觉参数与 Full Aligner 精度差异涉及的参数逐项同名。'
               'Full Aligner 317239.0 修复后的三个旋转频率缓冲区摘要均与流式原生侧一致，对流式推理的影响仍待验证。'), '',
              ('[Streaming rotary initialization](../support/evidence/stream-rotary-lifecycle-20261230.json) · Both adapters targeted the same 196 projections. '
               'In a two-module control, PyTorch created tensors on meta and initialized the rotary modules after replacing three buffers. '
               'Jittor created tensors on CPU and initialized the modules before replacement only. All three historical Jittor buffer digests in step 316780.0 matched zeros. The effect on generation remains unverified.'
               if english else '[流式推理旋转频率初始化](../support/evidence/stream-rotary-lifecycle-20261230.json) · 两端适配器选中了相同的 196 个投影。'
               '在两个旋转模块的独立对照中，PyTorch 在 meta 设备上创建张量，替换三个缓冲区后才初始化模块。'
               'Jittor 在 CPU 上创建张量，只在替换前初始化了模块。历史步骤 316780.0 的三个缓冲区摘要均匹配全零值。对生成结果的影响尚待验证。'), '',
              ('[Full and LoRA aligner logs](../support/evidence/align-first-sample.json) show first-step token accuracy '
               'of 50.68% on PyTorch and 4.063% on Jittor for both runs. A [read-only Full Aligner probe](../support/evidence/align-first-batch.json) '
               'recorded different first batches before the model ran. PyTorch received rows 34 and 26, Jittor rows 0 and 31. '
               'Steps 315641.0 and 315713.0 each ran one forward pass on one RTX 4090 without updating parameters. '
               'All 730 parameter digests matched after FP32 conversion. Storage types differed for 131 visual parameters '
               'and three rotary frequency buffers differed in value. The losses cannot be compared across different inputs. '
               'An [isolated Full Aligner sampler](../support/evidence/align-order-316395.json) reproduced all 19 batches '
               'for seeds 42 and 43 offline. Step 316395.0 on one RTX 4090 matched all ten first-batch fields and the token '
               'embedding output of 315641.0. The first observed difference was the visual patch input, BF16 on PyTorch '
               'and FP32 on Jittor. The losses were 0.571305 and 1.794521. Neither run updated parameters. '
               '[Step 316578.0](../support/evidence/align-cast-316578.json) found a BF16 patch weight on disk but FP32 '
               'both before and after assignment in the loader. The BF16 projection matched. With 131 visual parameters '
               'aligned in memory, the first visual block still differed at its output. Loss was 1.808219 with zero updates. '
               '[Step 317239.0](../support/evidence/align-frequency-317239.json) restored the three zero rotary frequency buffers in memory for Full Aligner. All 148 FP32 values matched the native reference. With the same ten input fields and no updates, loss fell to 0.575342 versus 0.571305 on PyTorch. The first visual block still differed. Both controls remain at L1.'
               if english else '[全量与 LoRA 对齐层训练日志](../support/evidence/align-first-sample.json)显示，两例首步词元准确率均为原生 '
               '50.68%、Jittor 4.063%。[全量对齐层首批只读对照](../support/evidence/align-first-batch.json)发现，进入模型前，'
               '原生首批索引为 34 和 26，Jittor 为 0 和 31。315641.0 和 315713.0 各在单张 RTX 4090 上执行一次前向，未更新参数。'
               '730 个参数转为 FP32 后的摘要全部一致，其中 131 个视觉参数的存储类型不同，另有 3 个旋转频率缓冲区数值不同。'
               '输入不同，两次损失不能直接比较。'
               '[全量对齐层独立采样对照](../support/evidence/align-order-316395.json)在种子 42 和 43 下均离线复现全部 19 批。'
               '316395.0 在单张 RTX 4090 上复现了 315641.0 的首批 10 个输入字段和词嵌入输出。首差在视觉投影输入，'
               '原生为 BF16，Jittor 为 FP32。首批损失分别为 0.571305 和 1.794521。两端均未更新参数。'
               '[316578.0](../support/evidence/align-cast-316578.json) 确认磁盘投影权重为 BF16，加载器赋值前后均为 FP32。'
               'BF16 投影已逐位一致。在内存中对齐 131 个视觉参数的精度后，首个视觉块的输出仍有差异，'
               '损失为 1.808219，未更新参数。[317239.0](../support/evidence/align-frequency-317239.json) 在全量对齐层首批前向前重新初始化三个全零旋转频率缓冲区，148 个 FP32 值均与原生一致。10 个输入字段相同，未更新参数。损失降至 0.575342，原生为 0.571305，首个视觉块输出仍不同。两项单卡对照均保留在 L1。')]
    lines += ['', ('[Vision training failures](../support/evidence/freeze-vit-325009.json) · Neither Jittor run with one data worker completed the first step. '
                   'Single-GPU LoRA 324811.0 and dual-GPU full training 325009.0 crashed during checkpoint RNG capture while another thread prepared position IDs. '
                   'With serial loading, LoRA exhausted memory on one GPU (324862.0). On two GPUs the rotary concatenation tried to write a cuda:1 value into a cuda:0 destination (324976.0). '
                   'Before full training, all 385 trainable tensor names and element counts matched PyTorch. Both language frequency buffers matched FP32 zeros. '
                   'None of the 20 visual frequencies fell in (0, 1]. The traces do not establish the cause of the crashes.'
                   if english else '[视觉主干训练失败记录](../support/evidence/freeze-vit-325009.json) · Jittor 使用一个数据加载线程时，单卡 LoRA 324811.0 和双卡全量训练 325009.0 均未完成第一步。'
                   '两次崩溃时主线程都在为梯度检查点保存随机数状态，另一线程正在准备位置索引。'
                   '串行加载时，单卡 LoRA 324862.0 显存不足，双卡 LoRA 324976.0 在拼接旋转频率时尝试将 cuda:1 的值写入 cuda:0。'
                   '全量训练前的 385 个可训练张量名称和元素数均与 PyTorch 一致。语言侧两个频率缓冲区的摘要均匹配 FP32 全零数组，视觉侧 20 个频率均不在 (0, 1] 内。现有调用栈无法确定崩溃原因。')]
    lines += ['', ('[Full Aligner label counts](../support/evidence/align-label-counts-315641.json) were reconstructed offline with the training template for all 38 examples. '
                   'The first four issued microbatches shared two of eight examples. They contained 146 supervised tokens on native (315641.0) and 1,280 on Jittor (315713.0). '
                   'Only the first microbatch ran forward, with 30 and 449 supervised tokens respectively. Its label hashes matched the reconstruction on both sides. '
                   'Steps 316395.0, 316578.0 and 317239.0 matched the native order for all four issued microbatches and the native labels for the first. These probes do not measure a full optimizer step.'
                   if english else '[Full Aligner 标签计数](../support/evidence/align-label-counts-315641.json)使用训练模板离线重建了全部 38 条样本。'
                   '两端最先发出的 4 个微批各含 8 条样本，仅 2 条重合。原生 315641.0 共 146 个有效标签，Jittor 315713.0 共 1,280 个。'
                   '两端都只对首个微批执行前向，分别有 30 和 449 个有效标签，均与历史标签摘要一致。'
                   '316395.0、316578.0 和 317239.0 已匹配原生的前 4 个微批顺序和首批标签。这些对照没有执行完整的参数更新步骤。')]
    lines += ['', ('[Full and LoRA Aligner metric windows](../support/evidence/align-window-314575.json) · '
                   'In the offline reconstruction, the last update used no images on native and four on Jittor. '
                   'Both native runs logged zero final gradient norm. The final training accuracy covers steps 2–5. '
                   'On the same 26 reconstructed evaluation labels, the rounded accuracies imply 15 correct on native for each run, '
                   '3 on Jittor Full and 4 on Jittor LoRA. These are inferred counts for the earlier runs. See the matched LoRA comparison below.'
                   if english else '[Full 和 LoRA Aligner 指标复核](../support/evidence/align-window-314575.json) · '
                   '离线重建的末步中，原生没有图像，Jittor 有 4 张图。两次原生训练的末步梯度范数均为零。末次训练准确率覆盖第 2 至 5 步。'
                   '用相同的 26 个重建验证标签和日志准确率反推，原生两例各答对 15 个词元，Jittor Full 和 LoRA 分别答对 3 和 4 个。'
                   '这些计数来自历史日志推算。下文另列 LoRA 同批复核。')]
    lines += ['', ('[LoRA aligner on matched batches](../support/evidence/cuda-unit-326553.en.md) · '
                   '326472.0 and 326553.0 matched all 19 training and two evaluation batches after restoring '
                   '131 frozen vision parameters to BF16. Gradients and weights were within tolerance. '
                   'Both runs reached 57.69% evaluation token accuracy on one RTX 4090 each. '
                   'AdamW replay on 327048.0 reproduced all five weight updates exactly on each backend. Both moments matched within tolerance.'
                   if english else '[LoRA 对齐层同批复核](../support/evidence/cuda-unit-326553.md) · '
                   '326472.0 和 326553.0 各用一张 RTX 4090。候选将 131 个冻结视觉参数恢复为 BF16 后，'
                   '19 个训练微批和两个验证批输入一致，梯度与参数均在容差内，验证词元准确率均为 57.69%。'
                   '327048.0 以两端各自的累积梯度回放 AdamW，逐次精确复现五步权重，两端的一阶矩和二阶矩差异均在容差内。')]
    lines += ['', ('[Full Aligner loss reconstruction](../support/evidence/align-loss-grid-317239.json) used the first 30 labels and the 146-label accumulation group. '
                   'With FP32 division and rescaling, only one FP32 sum reproduces the native loss in 315641.0 (83.410469 before scaling). '
                   'Rounding that sum to BF16 gives 83.5 and a loss of 0.571918. The loss in 317239.0 (0.575342) requires 84 under the same BF16 sum hypothesis. '
                   'Final rounding alone cannot explain the gap. This calculation does not identify the executed kernel or change acceptance.'
                   if english else '[Full Aligner 损失复核](../support/evidence/align-loss-grid-317239.json)使用首个微批的 30 个标签和累积组的 146 个标签。'
                   '按 FP32 先求均值再缩放，只有一个 FP32 总和能复现原生 315641.0 的损失，缩放前约为 83.410469。'
                   '仅将总和舍入到 BF16 得到 83.5，对应损失 0.571918。同一假设下，317239.0 的损失 0.575342 对应总和 84。'
                   '仅靠最后一次舍入无法解释差异。该计算未确定实际调用的内核，验收等级不变。')]
    lines += ['', ('[GOT-OCR HF CUDA v2](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.en.md) · '
                   'The recorded Transformers 5.13.0 configuration passed the original 200-character assertion and L2. '
                   if english else '[GOT-OCR HF CUDA v2](../support/evidence/f-astra3-got-ocr-l2-profile-20261220.md) · '
                   '记录的 Transformers 5.13.0 配置通过前 200 字符原断言及 L2。') + '`279410.0` → `280049.0`']
    lines += ['', ('[GOT-OCR input comparison](../support/evidence/got-ocr-inputs-275719.json) · Swift `ff512877` with Transformers 5.13.0 reproduced all 289 prompt IDs and identical 3,145,728 FP32 pixel values on both backends offline. '
                   'The 4.56.2 slow processor reproduced the BF16 input of 275774.0. Between 275774.0 and 275834.0, 9,388 pixel values changed across the same 1,808 tiles that changed at the first vision block input. '
                   'With identical pixels in 275834.0 and 279410.0, projection outputs differed at 476 elements, one outside tolerance. The repaired 280049.0 matched 279410.0 exactly at projection. No new CUDA pass.'
                   if english else '[GOT-OCR 输入对照](../support/evidence/got-ocr-inputs-275719.json) · 使用 Swift `ff512877` 和 Transformers 5.13.0 离线复核，两端均复现 289 个提示词元，3,145,728 个 FP32 像素值全部一致。'
                   '4.56.2 慢速处理器复现了 275774.0 的 BF16 输入。275774.0 与 275834.0 有 9,388 个像素值不同，涉及的 1,808 个图块与首个视觉块输入发生变化的位置完全重合。'
                   '275834.0 与 279410.0 的像素相同，投影输出有 476 项不同，其中 1 项超出容差。修复配置 280049.0 的投影输出与 279410.0 完全一致。未新增 CUDA 通过项。')]
    lines += ['', ('[OvisOCR2 inputs](../support/evidence/ovisocr2-template-inputs-20261230.json) · With Swift `ff512877`, both processors reproduced the 933 prompt IDs recorded in 280243.0 and 280810.0. All 4,952,064 FP32 image values matched between the offline runs. Both decoders reproduced the 480-character assertion from the saved IDs and first matched the template stop condition at token 226. The archived CUDA results remain specific to the repaired configuration.')
               if english else '[OvisOCR2 输入](../support/evidence/ovisocr2-template-inputs-20261230.json) · 在 Swift `ff512877` 下，两端均复现了 280243.0 和 280810.0 记录的 933 个提示词元。离线重建的 4,952,064 个 FP32 图像值全部一致。两端解码器从历史词元还原了断言中的 480 个字符，模板停止条件均在第 226 个词元首次命中。历史 CUDA 结果仍仅适用于修复配置。']
    lines += ['', ('[OvisOCR2 L2](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.en.md) passed under CUDA v2 for the recorded configuration · `280243.0` → `280810.0`. All 24 language layer outputs and 226 logits arrays matched exactly.'
                   if english else '[OvisOCR2 独立配置 L2](../support/evidence/f-astra3-ovisocr2-l2-profile-20261220.md) 按 CUDA v2 验收记录配置 · `280243.0` → `280810.0`。24 个语言层输出和 226 步 logits 全部逐位一致。')]
    lines += ['', '<a id="qwen-vl-replay"></a>', '',
              ('On one RTX 4090, 283298.0 replayed blocks 2–32 and the merger from native block 1 outputs. All final vision features matched for [Qwen2.5-VL-3B](../support/evidence/g-astra2-qwen2-5-vl-20261218.en.md) and [Qwen2-VL-2B](../support/evidence/g-astra2-qwen2-vl-20261218.en.md). In continuous Qwen2-VL inference, 283400.0 also matched the answer and all 76 argmax IDs from 282514.0. Across the vocabulary, 3,077,918 scores exceeded tolerance. Qwen2.5-VL run 286090.0 matched the answer and all 65 argmax IDs from 282539.0, with 4,972,256 scores outside tolerance. In isolated first-layer replay 283551.0, passing verified alignment attributes to Triton eliminated one RMSNorm and eight QKV differences for Qwen2-VL. Continuous probes 286500.0 and 286501.0 matched native visual features and prefill scores. Both replies diverged during decoding. With four warps, checked alignment and specialized reduction strides, both models reached fixed-request L2. Swift and pipeline matched all 19,751,680 scores for Qwen2.5-VL and 23,094,272 for Qwen2-VL. Same-GPU steps 286997.0 and 286945.0 reproduced all replies but exceeded the 3× latency limit for L4.'
               if english else '283298.0 在单张 RTX 4090 上从原生首块输出重放第 2 至 32 块和合并层。[Qwen2.5-VL-3B](../support/evidence/g-astra2-qwen2-5-vl-20261218.md) 和 [Qwen2-VL-2B](../support/evidence/g-astra2-qwen2-vl-20261218.md) 的最终视觉特征均逐位一致。Qwen2-VL 连续推理 283400.0 的回答和 76 步最高分 ID 与 282514.0 一致，全词表分数中 3,077,918 个超差。Qwen2.5-VL 连续推理 286090.0 的回答和 65 步最高分 ID 与 282539.0 一致，4,972,256 个分数超差。首层独立回放 283551.0 向 Triton 传入已核实的对齐属性后，Qwen2-VL 的 1 个 RMSNorm 差异和 8 个 QKV 差异均消失。连续推理探针 286500.0 和 286501.0 的视觉特征与预填充分数均匹配原生，解码时两项回复均分叉。固定 4 个 warp、检查对齐并特化归约步长后，两项通过固定请求 L2。Swift 和 pipeline 两路的 Qwen2.5-VL 共 19,751,680 个分数、Qwen2-VL 共 23,094,272 个分数均一致。同卡对照 286997.0 和 286945.0 的回复均一致，延迟比均高于 L4 的 3 倍上限。')]
    lines += ['', '<a id="deepseek-vl-response"></a>', '',
              ('[DeepSeek-VL](../support/evidence/g-astra2-deepseek-vl-20261218.en.md) returned the same 298 characters in 278161.0 and 278162.0. Vision features differed in that run. With fixes, isolated replay 283191.0 matched the encoder and projector outputs from 278161.0 byte for byte. Native 283262.0 and candidate 283669.0 matched all 171 TurboMind imports and 6,656,000 scores. L2 covers one image request. With corrected FP16 LayerNorm and automatic replay disabled, 286315.0 matched all 14 replies. [L4 review](../support/evidence/g-astra2-deepseek-vl-l4-20261221.en.md) verified latency and sampled memory ratios of 1.035 and 1.027 after correcting a CSV header parsing error.'
               if english else '[DeepSeek-VL](../support/evidence/g-astra2-deepseek-vl-20261218.md) 在同卡 278161.0 与 278162.0 的回答共 298 个字符，逐字相同。当时视觉特征有差异。修复后单独重放视觉分支，283191.0 的编码和投影与 278161.0 逐字节一致。原生 283262.0 与候选 283669.0 的 171 项 TurboMind 导入和 6,656,000 个分数全部一致。L2 仅覆盖单次图像请求。修复 FP16 LayerNorm 并关闭自动图重放后，286315.0 的 14 条回复均一致。纠正 CSV 表头解析错误后，[L4 复核](../support/evidence/g-astra2-deepseek-vl-l4-20261221.md)确认延迟与采样峰值显存比分别为 1.035 和 1.027。')]
    lines += ['', '<a id="gsm8k-paired"></a>', '',
              ('[Training evaluation 327085.0](../support/evidence/train-eval-327085.json) completed 20 updates with zero fallbacks. At the four GSM8K evaluations, the candidate scored 0, 1, 3 and 2 out of ten. Native 260806.0 scored 1, 2, 3 and 4. Quality differences remain open.'
               if english else '[训练评测 327085.0](../support/evidence/train-eval-327085.json) 完成 20 步且回退为零。四轮 GSM8K 每轮 10 题，候选答对 0、1、3、2 题，原生 260806.0 答对 1、2、3、4 题。质量差异待查。'),
              ('[GSM8K evaluations](../support/evidence/a-operator-localization-20261212.en.md#gsm8k-paired) at updates 5, 10, 15 and 20 of 260806.0 and 260840.0 matched on 13 of 40 extracted answers and two full responses. Training L2 remains open.'
               if english else '[GSM8K 逐题核验](../support/evidence/a-operator-localization-20261212.md#gsm8k-paired) 对照 260806.0 和 260840.0 第 5、10、15、20 步的 40 对记录，抽取答案相同 13 对，全文相同 2 对。训练 L2 仍待核验。')]
    lines += ['', '<a id="gptq-attention-replay"></a>', '',
              ('[GPTQ block 1](../support/evidence/a-gptq-block1-270496-20261216.en.md) replay 270629.0 matched on Q, K and V. Reconstructing the mask in 278994.0 and 279110.0 reproduced both archived outputs, including the single difference in 61,440 FP16 values. All three equivalent masks in 280476.0 retained that difference, as did cuDNN 9.19 in 280658.0. Native cuDNN in 281277.0 matched all candidate attention values. Ordered FP16 RMSNorm in 281331.0 matched block 1, but 3,891 last-position scores exceeded tolerance. After the SiLU repair, 281380.0 matched all 36 decoder outputs and 151,936 last-position scores for configured CUDA L2.'
               if english else '[GPTQ 第 1 层](../support/evidence/a-gptq-block1-270496-20261216.md) 回放 270629.0 的 Q、K、V 相同，278994.0 与 279110.0 重建掩码后均复现各自归档，61,440 个 FP16 值中仍有一处差异。280476.0 的三种等价掩码及 280658.0 的 cuDNN 9.19 均保留该差异。281277.0 原生指定 cuDNN 后注意力输出与候选全部一致。281331.0 使用有序 FP16 RMSNorm 后第 1 号块对齐，末位仍有 3891 个分数超差。修复 SiLU 后，281380.0 的 36 个解码块输出及 151936 个末位分数全部一致，限定配置 CUDA L2 通过。')]
    lines += ['', '<a id="dpo-frozen"></a>', '',
              ('[DPO adapter checks](../support/evidence/a-dpo-minimal-original-20261208.md#dpo-frozen) used native arrays saved before timeout in 278360.0 and candidate step 278390.0. All 303,872 logits matched across backends with each adapter held fixed. With matching inputs and initial trainable values, steps 278559.0 and 278562.0 differed on all 168 first-step LoRA B gradient tensors. Step 278682.0 matched all 1,966,080 zero-gradient LoRA A decay values after repair. With reduced-precision BF16 reduction disabled on both sides, 278738.0 matched all first-layer Q, K and V projection values with bias. In the two-step replay 278832.0, relative gradient errors were 4.69% and 6.40%. 281017.0 and 281031.0 isolated attention backend differences. Native cuDNN replay 281034.0 still had gradient errors of 4.58% and 6.24%. Explicit cuBLAS replay 281202.0 reduced the first error to 1.41%, with 6.23% on the second step. Native bias reduction control 281290.0 yielded 1.44% and 6.06%. Math SDPA replay 281571.0 / 281575.0 reduced these to 1.35% and 5.10%, with 687 and 22,680 gradient values outside tolerance. In 284336.0 the first-batch log probabilities matched exactly. The two gradient counts changed to 255 and 52,674. The last-block replay reduced mismatches across seven LoRA B weight gradients from 98 to zero (284801.0 to 285058.0). Step 286486.0 matched all 16 last-block observations and all 12 attention tensors after changing the repeated-head gradient reduction. Steps 281571.0 and 286553.0 matched all 8,798,208 gradient values across two controlled steps with math attention. Step 287260.0 matched all 180 fixed-prefix score vectors with separate K/V bias and expanded grouped heads. Step 287294.0 retained that match with grouped heads handled by the framework. [Step 290651.0](../support/evidence/a-dpo-full-bias-20261223.md) also matched all 180 score vectors with the original K/V linear calls. Step 291440.0 reproduced both parameter updates and all 672 final moment tensors exactly from archived candidate gradients. With the verified second update, 291509.0 matched all 180 native fixed-prefix score vectors. Official training L2 remains open.'
               if english else '[DPO 适配器对照](../support/evidence/a-dpo-minimal-original-20261208.md#dpo-frozen) 复用 278360.0 超时前保存的原生数组，候选由 278390.0 补齐。分别固定两份适配器后，两个后端共 303,872 个末位值相同。278559.0 和 278562.0 对齐输入及可训练初值后，首步 168 个 LoRA B 梯度张量均有差异。278682.0 修复后，LoRA A 零梯度衰减的 1,966,080 个值全部匹配。278738.0 在两端关闭 BF16 低精度归约后，首层带偏置 Q、K、V 投影逐值相同。278832.0 两步回放的梯度相对误差为 4.69% 和 6.40%。281017.0 和 281031.0 复核注意力后端差异。原生 cuDNN 回放 281034.0 仍有 4.58% 和 6.24% 的梯度相对误差。显式 cuBLAS 回放 281202.0 把首步降至 1.41%，第二步仍为 6.23%。281290.0 调整原生带偏置投影的归约后，两步分别为 1.44% 和 6.06%。数学注意力回放 281571.0 / 281575.0 降至 1.35% 和 5.10%，仍有 687 和 22680 个梯度值超差。284336.0 首批对数概率完全一致，两步梯度超差数变为 255 和 52674。末层回放 284801.0 至 285058.0 将七组 LoRA B 权重梯度差异从 98 个降至零，286486.0 调整重复头梯度的归约顺序后，末层 16 处观测和注意力 12 份张量均与原生逐位一致。281571.0 与 286553.0 在数学注意力受控回放中的两步共 8,798,208 个梯度值全部一致。287260.0 分开计算 K/V 偏置并展开分组头后，固定前缀的 180 个位置分数全部一致。287294.0 改由框架处理分组头后仍逐值一致。[290651.0](../support/evidence/a-dpo-full-bias-20261223.md) 保留 K/V 线性层原调用后，180 个位置的分数仍全部相同。291440.0 复用候选梯度，两步参数更新和末步 672 份动量张量均与原生逐值一致。291509.0 载入与第二步更新一致的参数后，固定前缀的 180 个位置分数均与原生逐值一致。官方训练 L2 仍待验证。')]
    lines += ['', ('[Llama 3.1](../support/evidence/a-llama3-20261218.en.md) matched all 40,015,872 scores in 280643.0. 280869.0 matched all 312 sampled IDs given fixed probabilities. 280892.0 independently matched all sampled IDs and active scores. Full acceptance covers the two dated prompts.'
                   if english else '[Llama 3.1](../support/evidence/a-llama3-20261218.md) 在 280643.0 的 40015872 个分数完全一致。280869.0 在固定概率下复现 312 个有效词元。280892.0 独立生成的采样词元与有效分数全部一致。完整验收限于两条固定日期提示。')]
    lines += ['', '<a id="qwen2-prefix-scores"></a>', '',
              ('[Qwen2-7B](../support/evidence/g-dataset-stream-20261217.en.md) matched all 1,520,640 scores at ten reconstructed divergence points in 280540.0. 280596.0 and 280619.0 matched all 430,189,056 scores on ten frozen cached trajectories with a shared RoPE buffer. 280874.0 and 280890.0 independently generated all 2,999 matching IDs on these ten prompts with a shared RoPE buffer. Full acceptance covers this configuration. Historical sampling remains unverified.'
               if english else '[Qwen2-7B](../support/evidence/g-dataset-stream-20261217.md) 在 280540.0 重建十个分歧点，1520640 个分数全部一致。280596.0 和 280619.0 共用 RoPE 缓冲区，十条冻结缓存轨迹的 430189056 个分数均一致。280874.0 和 280890.0 共享旋转频率，十条提示独立生成的 2999 个词元全部一致。完整验收限于该配置，历史采样仍未核验。')]
    lines += ['', '<a id="glm41-image-329914"></a>', '',
              ('[GLM-4.1V image templates](../support/evidence/glm41-image-329914.en.md) · CUDA L1 passed for the adapted image configuration. Steps 314982.0 and 329914.0 each matched Swift and Jinja on one RTX 4090. Both described the kitten and four sheep. The earlier quality failure in 329760.0 remains recorded.'
               if english else '[GLM-4.1V 图片模板](../support/evidence/glm41-image-329914.md) · 图片适配配置通过 CUDA L1。314982.0 与 329914.0 各用单张 RTX 4090，两端各自的 Swift 与 Jinja 回复一致，均正确描述小猫和四只羊。保留 329760.0 的任务质量失败。')]
    lines += ['', '<a id="gemma3n-audio-scores"></a>', '',
              ('[Gemma 3n E4B audio templates](../support/evidence/gemma3n-audio-324916.en.md) · CUDA L1 accepted. Steps 283176.0 and 324916.0 matched all four replies. The independent L2 check failed on 4,185,208 of 11,545,600 scores per template.'
               if english else '[Gemma 3n E4B 音频模板](../support/evidence/gemma3n-audio-324916.md) · 283176.0 和 324916.0 四次回复一致，原例按 CUDA L1 验收。独立分数 L2 未通过，每套模板 11,545,600 项中有 4,185,208 项超差。'), '',
              ('[Gemma 3n E4B audio](../support/evidence/a-gemma3n-20261218.en.md) steps 283176.0 and 284036.0 matched all 1,676 parameters and 186 buffers. Each backend passed the template equality assertion. Both templates diverged across backends at token 8. Step 294471.0 matched all four inputs to layer 0 in an isolated AltUp replay. CUDA L2 remains open.'
               if english else '[Gemma 3n E4B 音频](../support/evidence/a-gemma3n-20261218.md) 283176.0 与 284036.0 的 1,676 个参数和 186 个缓冲区全部一致。两端均通过模板一致性断言。跨框架比较时，两路均在第 8 个词元出现分歧。294471.0 独立回放 AltUp，第 0 层四支输入均与原生一致。CUDA L2 仍待验收。')]
    lines += ['', '<a id="keye-video-scores"></a>', '',
              ('[Keye video](../support/evidence/a-keye-vl-1-5-20261219.en.md) · CUDA v2 accepts the original 200-character assertion for `test_keye_vl_1_5` on Transformers 4.52.4. PyTorch 280731.0 and Jittor 280791.0 each used two RTX 4090 GPUs. All 854 parameters, 39 buffers and four generation inputs matched. Both runs produced finite scores and Jittor recorded zero fallbacks. The test does not assert full replies or scores. The separate L2 check failed on 2,469,520 of 9,116,160 scores with shared inputs. Token 60 differed. Training, recovery and performance do not apply.'
               if english else '[Keye 视频](../support/evidence/a-keye-vl-1-5-20261219.md) · 按 CUDA v2 验收 Transformers 4.52.4 下 `test_keye_vl_1_5` 原例的前 200 字符断言。PyTorch 280731.0 与 Jittor 280791.0 各用两张 RTX 4090。854 个参数、39 个缓冲区和四个生成输入一致，两端分数全部有限，候选零回退。原例未断言完整回复或分数。独立分数 L2 未通过，同输入的 9,116,160 个分数中有 2,469,520 个超差，第 60 个词元不同。训练、恢复和性能不适用。')]
    lines += ['', '<a id="merge-training"></a>', '',
              ('[LoRA merge training](../support/evidence/b-lora-merge-unobserved-state-20261211.en.md) compared 280799.0 and 280803.0. After matching initial weights and both batches, relative gradient errors were 2.46% and 5.15%. Zero masks differed at four and six entries. A later controlled replay (285026.0) matched the first loss and all 336 gradient tensors exactly. [Step 290211.0](../support/evidence/a-merge-optimizer-20261222.md) matched both updates and all 672 moment tensors with archived gradients. Step 290243.0 matched both losses during consecutive training and all gradient, parameter and moment comparisons met tolerance with matching zero positions. Step 291267.0 matched all 290 merged tensors within tolerance and reproduced the saved response. Step 291451.0 matched all 23,550,080 scores across 155 generated tokens. Step 291729.0 restored all 672 AdamW moments on CUDA from a reconstructed checkpoint. Recovery from the original candidate checkpoint remains unverified.'
               if english else '[LoRA 合并前训练](../support/evidence/b-lora-merge-unobserved-state-20261211.md) 对照 280799.0 与 280803.0。统一初值及两批输入后，梯度相对误差为 2.46% 和 5.15%，零值位置分别差 4 处和 6 处。 后续受控回放 285026.0 的首批损失与 336 份梯度逐位一致，[290211.0](../support/evidence/a-merge-optimizer-20261222.md) 使用归档梯度，两次参数更新和 672 份动量均一致。290243.0 连续两批训练的损失均相同，梯度、参数与动量均无超差，零值位置一致。291267.0 的 290 份合并权重均在容差内，生成回复与存档一致，291451.0 的 155 个生成词元及 23,550,080 个分数逐值一致。291729.0 从重建检查点恢复全部 672 份 AdamW 动量至 CUDA，尚未验证原候选检查点的恢复。')]
    lines += ['', '<a id="classification-adapters"></a>', '',
              ('All adapter tensors differed at four shared saved steps for [Qwen2.5](../support/evidence/a-cls-llm-prefetch-fixed-20261209.en.md) and two for [InternVL2](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.en.md). With shared initial values, 280332.0 and 280428.0 measured 5.67% and 2.28% relative gradient error on the first InternVL2 microbatch. Step 283872.0 matched the native loss and score-head gradients, with 1,182 LoRA B values still outside tolerance. Step 284394.0 matched the native frozen QKV outputs and input gradients in an isolated recomputation probe. Step 284802.0 failed the pre-fix replay assertion. Against native gradients, all 4,400,896 values met tolerance and zero positions matched. [InternVL2 replay](../support/evidence/a-classification-replay-20261221.md) 286942.0 matched the loss, 70 intermediate tensors and all 4,400,896 gradient values exactly before the first update. Step 287166.0 matched all four accumulated gradients exactly. Parameters and both moments met tolerance after one update. Step 287245.0 replayed the clipped gradients from 287221.0 and matched all parameters and moments exactly. Steps 283806.0 and 283870.0 matched the first Qwen2.5 classification loss and all gradient zero positions. All 9,235,456 gradient values met tolerance. In a controlled Qwen2.5 replay, 291711.0 matched all four accumulated gradients, the first parameter update and both AdamW moments exactly. Step 294459.0 matched all 67 accumulated LoRA B gradients in isolated layer replays of microbatches 18 and 19. After restoring microbatch 18, step 294597.0 matched both losses and all 393 accumulated gradients per microbatch at 19 and 20. Step 292531.0 matched all 23 observations in the isolated InternVL2 attention replay for microbatch 30. Step 292553.0 matched the losses and accumulated gradients on microbatches 30–32. Step 292668.0 also matched microbatches 33–40 in two segments initialized from native parameters. Step 292726.0 separately matched parameters and both moments after updates 9 and 10 using archived native gradients. Training L2 remains open.'
               if english else '[Qwen2.5](../support/evidence/a-cls-llm-prefetch-fixed-20261209.md) 的四对同步数检查点与 [InternVL2](../support/evidence/a-cls-mllm-prefetch-fixed-20261209.md) 的两对检查点中，每个适配器张量都有差异。共享初值后，280332.0 和 280428.0 的 InternVL2 首批梯度相对误差为 5.67% 和 2.28%。283872.0 的损失和评分头梯度与原生一致，LoRA B 梯度仍有 1,182 个值超差。284394.0 的冻结 QKV 局部重计算输出和输入梯度与原生逐位一致。284802.0 未复现修复前候选的梯度，相关断言失败。与原生对照时，4,400,896 个梯度值均满足容差，零值位置一致。[InternVL2 首批回放](../support/evidence/a-classification-replay-20261221.md) 286942.0 的损失、70 个中间张量及全部 4,400,896 个梯度值与原生一致，尚未更新参数。287166.0 四次累积梯度均逐值一致，首次更新后参数和两组矩估计均在容差内。287245.0 复用 287221.0 裁剪后的梯度，首次更新的参数及两组矩估计均逐值一致。283806.0 与 283870.0 的 Qwen2.5 分类首微批损失和梯度零值位置一致，9,235,456 个梯度值均满足容差。 291711.0 的 Qwen2.5 受控回放中，四次累积梯度、首次更新后的参数及两组 AdamW 矩估计均与原生逐值一致。294459.0 分层回放第 18、19 微批，67 组 LoRA B 累积梯度逐值一致。294597.0 恢复第 18 微批状态后，第 19、20 微批损失和每批 393 组累积梯度均逐值一致。292531.0 的 InternVL2 第 30 微批注意力独立回放中，23 处观测与原生一致。292553.0 第 30 至 32 微批的损失和累积梯度逐值一致。292668.0 从两组原生参数分段回放，第 33 至 40 微批也逐值一致。292726.0 另用原生归档梯度连续更新，第 9、10 步参数和两组动量均逐值一致。训练 L2 仍待验收。')]
    lines += ['', '<a id="embedding-inputs"></a>', '',
              ('[Embedding input check](../support/evidence/a-embedding-candidate-original-269015-20261216.en.md) 279388.0 matched all 392 initial LoRA tensors and all 437 ordered microbatches. Steps 279431.0 and 279577.0 found a 3.11% gradient difference after four microbatches. Step 284337.0 first diverged at block 0. Step 286320.0 matched all 28 block outputs on the first microbatch. The subsequent isolated replay 286555.0 matched 16,384 normalized values and their input gradients. [Step 287213.0](../support/evidence/a-embedding-attention-replay-20261221.md) matched InfoNCE loss and all 8,192 input gradients. Step 287234.0 matched all four losses and 392 accumulated gradients per microbatch before the first update. Step 292388.0 matched eight arrays in the isolated normalization replay on microbatch 38. Step 292488.0 matched losses and accumulated gradients on microbatches 38–40. Training L2 remains open. [ModernBERT](../support/evidence/a-modernbert-original-269473-20261216.en.md) 279426.0 matched the five archived input hashes and 137 of 138 initial parameters. Step 279641.0 verified corrected truncation bounds, while the classifier hash still differed. Even with shared initial values, all 138 gradients differed at 279905.0. After the LayerNorm fix, classifier output error dropped from 86.45% to 0.24% at 280024.0. Step 280053.0 reduced the gradient error to 0.56% with six zero mismatches. Step 280164.0 verified FP32 residual arithmetic but classifier error rose to 0.35%. Step 280253.0 measured 0.52% gradient error and nine zero mismatches. Step 284347.0 matched all 11 classifier replay checks exactly. Step 292430.0 matched all 82,944 values in the isolated layer 0 MLP LayerNorm replay with gradients disabled. Step 292504.0 matched 224 encoder observations against controlled cuDNN, with six head differences. Step 292590.0 matched all 1,536 head inputs in an isolated pooling replay. In step 292802.0 all six head observations matched for each of two saved inputs. Step 294303.0 replayed the head with the native output gradient and matched the input gradient and four parameter gradients exactly. [Step 286948.0](../support/evidence/a-classification-replay-20261221.md) matched embedding normalization and the first QKV projection. The first difference was at the attention output projection input. [Step 287192.0](../support/evidence/a-embedding-attention-replay-20261221.md) isolated five differences in 82,944 attention outputs. Training L2 remains open.'
               if english else '[向量模型输入检查](../support/evidence/a-embedding-candidate-original-269015-20261216.md) 279388.0 的 392 个 LoRA 初值与 437 个微批逐批一致。279431.0 与 279577.0 在四次累积后梯度相对误差为 3.11%。284337.0 在第 0 层首次出现偏差。286320.0 的首微批 28 层输出均与原生一致。随后 286555.0 的独立归一化回放中，16,384 个输出和对应输入梯度均逐位一致。[287213.0](../support/evidence/a-embedding-attention-replay-20261221.md) 的 InfoNCE 损失与全部 8,192 个输入梯度值完全一致。287234.0 首次更新前的四次损失及每个微批累积的 392 份梯度均逐值一致。292388.0 在第 38 微批的归一化独立回放中匹配全部八个数组。292488.0 第 38 至 40 微批损失和累积梯度逐值一致。训练 L2 仍待验证。[ModernBERT](../support/evidence/a-modernbert-original-269473-20261216.md) 279426.0 匹配全部五处归档输入哈希和 138 个初值中的 137 个。279641.0 验证了截断边界修复，分类头哈希仍不同。279905.0 共享初值后 138 个梯度仍有差异。280024.0 验证 LayerNorm 修复后分类头输出相对误差从 86.45% 降至 0.24%。280053.0 的梯度相对误差降至 0.56%，零值位置仍差 6 处。280164.0 验证了 FP32 残差加法，分类头相对误差升至 0.35%。280253.0 的梯度相对误差为 0.52%，零值位置差 9 处。284347.0 分类头回放的 11 处结果逐位一致。292430.0 关闭梯度跟踪后，首层 MLP 前的 LayerNorm 独立回放中 82944 个值逐值一致。292504.0 与指定 cuDNN 的原生记录相比，编码器 224 处一致，分类头 6 处不同。292590.0 独立回放池化后，分类头输入的 1536 个值逐值一致。292802.0 用两份已保存的输入独立回放分类头，两路各六处观测均逐值一致。294303.0 使用原生输出梯度回放分类头，输入梯度和四组参数梯度均逐值一致。[286948.0](../support/evidence/a-classification-replay-20261221.md) 的嵌入归一化和首层 QKV 投影均与原生一致，首差位于注意力输出投影的输入。[287192.0](../support/evidence/a-embedding-attention-replay-20261221.md) 定位到 82,944 个注意力输出中的 5 个差异。训练 L2 仍待验收。')]
    lines += ['', ('[ZeRO-3 step 294286.0](../support/evidence/a-resume-only-model-20261218.en.md) matched all 168 dropout RNG ranges between forward and recomputation. The first loss still differed from native.'
                  if english else '[ZeRO-3 验证 294286.0](../support/evidence/a-resume-only-model-20261218.md) 的首轮与重算在 168 处 dropout 的随机数区间一致，首批损失仍与原生不同。')]
    lines += ['', '<a id="regression-checkpoints"></a>', '',
              ('Steps 279294.0 and 279296.0 matched the 25-step schedules for [text](../support/evidence/e-reg-llm-20261217.en.md) and [multimodal regression](../support/evidence/e-reg-mllm-20261217.en.md). All 392 LoRA tensors differed in each comparison. Steps 279320.0 and 279380.0 matched both first batches and found initial differences in LoRA A and the score heads. With shared initial values, 279435.0 measured relative gradient errors of 2.74% and 1.29%. Against 283776.0, steps 283821.0 and 283823.0 matched both first-batch losses and all gradient zero positions. Text regression had no out-of-tolerance gradients and multimodal regression had 238 out-of-tolerance values. After the RMSNorm change, 285391.0 matched the final two layers of multimodal regression but had 283 out-of-tolerance values overall. [Controlled checks](../support/evidence/a-regression-update-adjoint-20261222.md) matched the text optimizer update on archived gradients (290234.0) and seven multimodal backward observations (290224.0). Step 290348.0 reduced the first multimodal batch to nine differing gradient values, all within tolerance, with matching zero positions. Step 291264.0 matched the isolated K projection gradient with saved inputs. With ordered head reduction, 291482.0 matched both the K projection gradient and the LoRA B gradient on saved inputs. Step 292492.0 matched the fourth AdamW update in both isolated regression replays after restoring moment dtypes. Step 290749.0 still had 56 gradient zero mismatches at microbatch eight. Text regression replay 291300.0 matched all 14 observations across two microbatches with fixed native gradients at the QKV outputs. In 291481.0, three K projection gradient values differed across the two microbatches. Training L2 remains open.'
               if english else '279294.0 和 279296.0 分别对齐[文本回归](../support/evidence/e-reg-llm-20261217.md)和[多模态回归](../support/evidence/e-reg-mllm-20261217.md)的 25 步训练。两项的 392 个 LoRA 张量均有差异。279320.0 和 279380.0 核对首批输入一致，LoRA A 与评分头的初值不同。279435.0 共享初值后两项梯度相对误差为 2.74% 和 1.29%。283821.0 和 283823.0 与 283776.0 的首批损失和梯度零值位置均一致。文本回归梯度无超差，多模态回归有 238 个值超差。调整 RMSNorm 后，285391.0 的多模态回归末两层梯度全部一致，全模型超差值增至 283 个。[受控验证](../support/evidence/a-regression-update-adjoint-20261222.md)中，290234.0 的文本回归归档梯度更新和 290224.0 的多模态反向七处观测均逐值一致。290348.0 的多模态首批梯度仅剩 9 个值不同，均在容差内，零值位置一致。291264.0 固定输入后，单独回放的 K 投影梯度完全一致。291482.0 使用有序归约后，归档输入下的 K 投影梯度和 LoRA B 梯度均与原生一致。292492.0 按参数类型恢复双矩后，两组回归的第 4 步 AdamW 独立更新均逐值一致。290749.0 连续训练至第 8 个微批时，梯度仍有 56 处零值位置不同。文本回归 291300.0 固定原生 QKV 输出梯度后，两个微批的 14 处观测均一致。291481.0 回放注意力反向传播时，两批 K 投影梯度合计有 3 个值不同。训练 L2 仍待验收。')]
    lines += ['', '<a id="reward-gkd-checkpoints"></a>', '',
              ('The archived [reward model](../support/evidence/a-ppo-rm-20261218.en.md) and [multi-turn GKD](../support/evidence/a-gkd-multi-turn-20261219.en.md) adapters had relative errors of 2.31% at step 13 and 7.11% at step 99 respectively. With the same native step-13 adapter merged, both runtimes scored one 253-token reward input at 3.65625. In a controlled overflow test, the repaired AdamW skip signals matched across 13 attempts in both modes. Step 292436.0 matched the reward model scheduler at three checkpoints, with 56,619 adapter values still outside tolerance at step 13. Step 294453.0 matched the layer 0 RMSNorm output and input gradient under a fixed upstream gradient. Training L2 remains open.'
               if english else '[奖励模型](../support/evidence/a-ppo-rm-20261218.md) 第 13 步和[多轮 GKD](../support/evidence/a-gkd-multi-turn-20261219.md) 第 99 步的归档适配器相对误差分别为 2.31% 和 7.11%。 两端合并同一份原生第 13 步适配器后，对同一条 253 词元输入的奖励分数均为 3.65625。受控溢出测试中，修复后的 AdamW 在两种模式下各 13 次跳步信号均与原生一致。292436.0 的奖励模型调度器在三个检查点均与原生一致，第 13 步仍有 56619 个适配器值超差。294453.0 回放奖励模型第 0 层 RMSNorm，输出及固定上游梯度下的输入梯度均逐值一致。训练 L2 仍待验收。')]
    lines += ['', ('[Six SFT training comparisons](../support/evidence/sft-training-metrics-20261230.json) cover AWQ, BNB, HQQ, GPTQ, `test_llm_transformers_4_33` and prediction with generation. Each pair used the same model revision and training length. All 34 logged learning rates matched. Loss and gradient norm differed at every recorded point, starting at step 1. Each run used one RTX 4090. Only the GPTQ pair used the same physical card. Four native runs were checkpoint controls and two ran pytest. Candidate 275414.0 passed pytest but the wrapper exited with code 124. Matching printed examples do not establish batch order or initialization. These comparisons use the precision of the logs and leave acceptance levels unchanged.' if english else '[六项 SFT 训练记录](../support/evidence/sft-training-metrics-20261230.json)覆盖 AWQ、BNB、HQQ、GPTQ、`test_llm_transformers_4_33` 和生成评估。每对使用相同模型版本和训练步数。34 对日志中的学习率全部一致，损失和梯度范数从首步起每次均有差异。每次各用一张 RTX 4090，仅 GPTQ 的两次记录来自同一张卡。原生侧四项使用检查点对照，另两项使用 pytest。生成评估候选 275414.0 的 pytest 通过，外层退出码为 124。打印样例相同不能证明批次顺序或初值相同。此处仅比较日志精度下的数值，验收等级不变。'), '']
    lines += ['', ('[AWQ LoRA updates](../support/evidence/awq-adapter-deltas-20261230.json) · At step 25, the relative error was 2.80% for the concatenated A and B factors and 31.46% for the weight update `4 × BA`. Across five checkpoint pairs, `gate_proj` and `up_proj` accounted for about 78% of the squared update error. The first saved pair was at step 5, so the comparison cannot identify where training first diverged.')
               if english else '[AWQ LoRA 权重增量](../support/evidence/awq-adapter-deltas-20261230.json) · 第 25 步，拼接 A、B 参数的相对误差为 2.80%，权重增量 `4 × BA` 的相对误差为 31.46%。五对检查点中，`gate_proj` 和 `up_proj` 合计占增量误差平方和约 78%。最早保存的检查点在第 5 步，无法据此定位训练首次分叉。']
    lines += ['', ('[BNB batch shapes](../support/evidence/bnb-padded-rows-20261230.json) · At all 11 training and evaluation log entries in Jittor step 275501.0, the first appearances of padded row counts matched the offline replay for both projection widths. Each width had 88 training shapes and one evaluation shape. Repeated shapes, sample identity and gradients remain unverified.'
                   if english else '[BNB 批次形状](../support/evidence/bnb-padded-rows-20261230.json) · Jittor 步骤 275501.0 的 11 个训练与验证记录点中，两个投影宽度的填充行数首次出现顺序均与离线重建一致。每个宽度包含 88 种训练形状和 1 种验证形状。重复形状的顺序、样本身份及梯度仍待核实。')]
    lines += ['', ('[Qwen-7B-Chat input replay](../support/evidence/qwen7-tokenizer-replay-20261230.json) · The original QWenTokenizer and Qwen2 produced identical input ID and label digests for 198 training and two validation examples. All 89 distinct padded row counts first appeared in the same order as in Jittor step 276986.0. Both historical runs used Transformers 4.56.2. The logs cannot confirm the identity of every batch, and first-step losses differed.'
                   if english else '[Qwen-7B-Chat 输入复核](../support/evidence/qwen7-tokenizer-replay-20261230.json) · 使用原版 QWenTokenizer 和 Qwen2 分词器处理 198 条训练样本与 2 条验证样本，输入 ID 和标签摘要均一致。89 种填充行数首次出现的顺序与 Jittor 步骤 276986.0 相同。两端历史运行均使用 Transformers 4.56.2。日志无法确认每批样本的身份，两端首步损失仍有差异。')]
    lines += ['', ('[SFT token counts](../support/evidence/sft-label-windows-20261230.json) from an offline Qwen2 replay are consistent with 88 printed training accuracies across seven tests. For five tests with 25 training steps each, 12 of 25 paired evaluations imply equal numbers of correct tokens out of 205. All 25 validation losses differ. The replay cannot establish historical batch order or prediction equality. Acceptance levels are unchanged.'
                   if english else '[SFT 监督词元复核](../support/evidence/sft-label-windows-20261230.json)使用 Qwen2 分词器离线重建分母，七项测试的 88 条训练准确率均与重建结果相容。五项带验证的 25 步对照每次验证有 205 个监督词元，25 对记录中有 12 对推算的命中数相同，验证损失则逐次不同。无法由此证明历史批次顺序或预测内容相同，验收等级不变。'), '']
    lines += ['', ('[Generation evaluation during SFT](../support/evidence/sft-prediction-evaluation-20261230.json) '
                   'compares native control 279225.0 with candidate 275414.0. Both selected step 5 by ROUGE-L and '
                   'neither reloaded the best checkpoint at the end. At steps 5, 10 and 15, respectively 2, 3 and 4 '
                   'of four replies matched. All four reported scores matched at step 15 despite differences in 392 '
                   'adapter tensors. At step 17 all four scores differed again (ROUGE-L 50.716973 vs 51.608008). '
                   'Only aggregate scores were compared at step 17. Candidate replies and final weights remain '
                   'unverified. The outer exit code remains 124.' if english else
                   '[SFT 生成评估](../support/evidence/sft-prediction-evaluation-20261230.json)中，原生对照 279225.0 '
                   '和候选 275414.0 均按 ROUGE-L 选中第 5 步，结束时均未重新加载最佳检查点。第 5、10、15 步的四条回复中，'
                   '分别有 2、3、4 条相同。第 15 步四项评分一致，但适配器仍有 392 个张量不同。第 17 步四项评分再次出现差异，'
                   'ROUGE-L 分别为 50.716973 和 51.608008。末步仅比对汇总分数，候选逐条回复和末步权重尚未核实。外层退出码仍为 124。'), '']
    lines += ['', '<a id="quantized-adapter-logits"></a>', '',
              ('[AWQ](../support/evidence/a-awq-20261218.en.md) and [GPTQ](../support/evidence/a-gptq-20261218.en.md) checks in 278691.0 and 278692.0 reused step-25 adapters. Both matched the native top token. Maximum absolute logit differences were 0.06934 and 0.02734 respectively. Both remain at L1. With FlashAttention 2, AWQ 283047.0 (split_k_iters=1) and GPTQ 283045.0 each matched all 152,064 native final-position logits for one fixed prompt. Training parity remains open. Step 279236.0 matched the AWQ 25-step schedule with 2.80% final adapter relative error. Steps 279227.0 and 279229.0 matched the 25-step schedules for [BNB](../support/evidence/a-bnb-20261218.en.md) and [HQQ](../support/evidence/a-hqq-20261218.en.md). Final adapter relative errors were 2.80% and 3.27%.'
               if english else '[AWQ](../support/evidence/a-awq-20261218.md) 和 [GPTQ](../support/evidence/a-gptq-20261218.md) 在 278691.0 和 278692.0 复用第 25 步适配器，首选词元均与原生一致。末位输出最大绝对差分别为 0.06934 和 0.02734，均维持 L1。启用 FlashAttention 2 后，AWQ 283047.0（split_k_iters=1）与 GPTQ 283045.0 在固定提示下各有 152,064 个末位分数与原生逐位相同，训练仍待对齐。279236.0 对齐 AWQ 的 25 步训练，末步适配器相对误差为 2.80%。279227.0 和 279229.0 分别对齐 [BNB](../support/evidence/a-bnb-20261218.md) 与 [HQQ](../support/evidence/a-hqq-20261218.md) 的 25 步训练，末步适配器相对误差为 2.80% 和 3.27%。')]
    lines += ['', '<a id="arc-predictions"></a>', '',
              ('[ARC evaluation](../support/evidence/a-arc-20261219.en.md) completed on one RTX 4090 in 278283.0. Both backends scored 6/10 on each subset. Extracted answers matched on 19 of 20 questions. Full acceptance includes fixed-order CUDA L2 in 280968.0 and 280971.0 with identical scores and predictions, 6/10 Easy and 5/10 Challenge.'
               if english else '[ARC 评测](../support/evidence/a-arc-20261219.md) 在 278283.0 单张 RTX 4090 上完成。两个子集两端均得 6/10，20 题中 19 题提取答案相同。完整验收包含 280968.0 和 280971.0 的固定顺序 CUDA L2，分数与预测全部一致，Easy 为 6/10，Challenge 为 5/10。')]
    lines += [('[RealWorldQA inputs](../support/evidence/realworldqa-inputs-20261230.json) · Offline checks reproduced the same grids and all 82,536,384 FP32 pixel values across ten images in both environments. Omitting the second JPEG encoding changed nine images. The archived service counted 84 generated tokens per side. Retokenizing the replies yields 74 and cannot recover the original token IDs.'
               if english else '[RealWorldQA 输入](../support/evidence/realworldqa-inputs-20261230.json) · 两端离线重建的十张图网格一致，82,536,384 个 FP32 像素值全部相同。省略第二次 JPEG 编码会改变九张图。两端服务各记录 84 个生成词元，回复重新分词后各有 74 个词元，无法还原原始生成 ID。'), '']
    lines += ['', '<a id="realworldqa-ten"></a>', '',
              ('[RealWorldQA quality check](../support/evidence/g-astra2-realworldqa-20261220.en.md) on one RTX 4090 in 280202.0 received all ten responses before scoring. The candidate matched the native aggregate at 7/10. The earlier 0/10 in 254758.0 stands. Native step 284026.0 matched all ten predictions and scores from 280202.0. Numerical CUDA L2 remains open.'
               if english else '[RealWorldQA 质量复测](../support/evidence/g-astra2-realworldqa-20261220.md) 在 280202.0 单张 RTX 4090 上完成。候选端在评分前收到 10 份响应，答对 7 题，与原生总分一致。旧作业 254758.0 的 0 分记录保留，原生 284026.0 与候选 280202.0 的十题预测和判分逐项相同，数值 CUDA L2 仍待验证。')]
    lines += ['', ('[Official pytest 324847.0](../support/evidence/realworldqa-pytest-324847.json) passed on one RTX 4090 with the same adapted Swift profile and a 1,200-second loopback timeout. All ten responses arrived before scoring. Predictions and scores matched native 284026.0 item by item (7/10). The parent and server at shutdown each recorded zero fallbacks. A semaphore cleanup warning followed shutdown. Native pytest 250619.0 also scored 7/10. The original ten-item task is accepted with backend-specific imports and Qwen generation position handling. Training and performance do not apply. No tensor-level L2 claim.'
                   if english else '[官方 pytest 324847.0](../support/evidence/realworldqa-pytest-324847.json) 沿用上述 Swift 适配配置，回环请求超时为 1200 秒，在单张 RTX 4090 上通过。评分前收到全部十条回复，预测和判分与原生 284026.0 逐题相同，答对七题。父进程和服务关闭时的回退计数均为零。关闭后出现信号量清理警告。原生 pytest 250619.0 同样答对七题。按后端加载依赖并由 Qwen 生成位置编码的配置通过原例十题验收。训练和性能不适用，未授予张量 L2。')]
    lines += ['', ('[ChatGLM4 layer 0](../support/evidence/g-astra2-chatglm4-qkv-293490.json) · Ordered reduction in 293074.0 and CUDA rsqrtf in 293095.0 matched all 741,888 first-layer QKV values with fused bias. Segmented attention and layer output matched bit for bit in 293453.0 and 293490.0. Full L2 remains open.'
                   if english else '[ChatGLM4 首层](../support/evidence/g-astra2-chatglm4-qkv-293490.json) · 293074.0 调整归约顺序，293095.0 使用 CUDA rsqrtf，配合融合偏置后首层 741,888 个 QKV 值逐位一致。293453.0 与 293490.0 分段回放的注意力和首层输出逐位一致。完整 L2 仍未通过。')]
    lines += ['', '<a id="omni-text-component"></a>', '',
              ('[Component replay](../support/evidence/b-astra2-omni-text-20261220.en.md) · Segmented Qwen2.5-Omni replay matched the native logits for nine text predictions and 25 image predictions. Standalone CUDA kernels matched all 12 filter coefficients, 64 inverse frequencies and 12 diagnostic sums under default initialization. In 292863.0, Jittor CUDA tensors with external initialization matched the native filter, inverse frequencies, mixed sums and full FP32 and BF16 position tables. In 292886.0, blockwise reads matched both archived weight digests for the output head and token embeddings. [Official L2](../support/evidence/b-omni-vision-313090.en.md) passed in 313090.0 with all 68 prediction vectors identical.'
               if english else '[分段复现](../support/evidence/b-astra2-omni-text-20261220.md) · Qwen2.5-Omni 分段复现的 9 个文本预测和 25 个图文预测均与原生逐值相同。独立 CUDA 核函数已复现默认初始化的 12 个滤波系数、64 个逆频率值和 12 个组合求和结果。292863.0 使用外部初始化函数写入 Jittor CUDA 张量，滤波器、逆频率、混合和与 FP32 和 BF16 全表均逐位一致。292886.0 分块读取输出层与词嵌入权重，两份摘要均与存档一致。[官方 L2](../support/evidence/b-omni-vision-313090.md) 已在 313090.0 通过，68 个预测向量全部相同。')]
    lines += ['', '<a id="sft-paired-logits"></a>', '',
              ('[SFT resume and template](../support/evidence/a-sft-originals-20261208.md) passed both shared-weight inference comparisons in 278277.0 on one RTX 4090. Each comparison matched all 151,936 last-position logits. With the native CUDA offset restored, 292458.0 matched all 144 forward observations on the first resumed microbatch. Step 279026.0 matched the native CUDA RNG offsets across four template microbatches. Relative gradient error fell from 24.06% to 2.95%, with 980 zero-mask mismatches. Steps 281320.0 and 281322.0 reduced these to 1.18% and 905 positions. Step 283220.0 matched the native output and input gradient exactly when replaying the frozen output layer on a sliced sequence. On the first microbatch, 283316.0 matched all six LoRA B tensors for layer 23 up_proj and q_proj. Training L2 remains open.'
               if english else '[SFT 恢复和模板](../support/evidence/a-sft-originals-20261208.md) 在 278277.0 的同一张 RTX 4090 上通过两项共享权重推理对照，每项 151,936 个末位值全部相同。292458.0 恢复原生 CUDA 随机偏移后，续训首个微批的 144 处前向结果全部一致。279026.0 的模板前四个微批次 CUDA 随机计数均与原生一致，梯度相对误差从 24.06% 降至 2.95%，零值位置仍有 980 处差异。281320.0 与 281322.0 的归约对照中，误差降至 1.18%，零值位置相差 905 处。283220.0 回放冻结输出层的序列切片，前向结果与输入梯度均和原生逐位一致。283316.0 首个微批次的第 23 层 up_proj 与 q_proj 共六份 LoRA B 张量均逐位一致。训练 L2 仍待核验。')]
    lines += ['', '<a id="sft-state-readback"></a>', '',
              ('Step 278321.0 reloaded [epoch](../support/evidence/a-epoch-20261218.en.md) and [eval_strategy](../support/evidence/a-eval-strategy-20261218.en.md) adapters in separate processes. Generated length or wording changed. With Transformers 4.56.2, steps 279186.0 and 279188.0 matched the candidate step counts of 39 and 25, with final adapter relative errors of 3.56% and 2.98%. '
               'Steps 278353.0 and 278355.0 restored AdamW states from three [predict_with_generate](../support/evidence/a-predict-with-generate-20261218.en.md) checkpoints and one [Liger](../support/evidence/a-liger-sft-20261218.en.md) checkpoint, respectively. Each check used one RTX 4090. Full training resume remains untested. Liger replay 291564.0 matched all 39 native score vectors using the same adapter and fixed prefix. In step 292841.0 all 39 draws and 40 RNG states matched on a shared probability matrix. [Liger generation](../support/evidence/cuda-unit-320155.en.md) matched all 40 tokens and the first 39 score vectors in 320043.0. The repaired final vector matched in prefix replay 320155.0. Step 279225.0 matched 9 of 12 generated responses across steps 5, 10 and 15, including all four at step 15.'
               if english else '278321.0 在独立进程重载 [epoch](../support/evidence/a-epoch-20261218.md) 和 [eval_strategy](../support/evidence/a-eval-strategy-20261218.md) 适配器，生成长度或措辞有变化。279186.0 和 279188.0 采用 Transformers 4.56.2 后分别与候选同为 39 和 25 步，末步适配器相对误差为 3.56% 和 2.98%。'
               '278353.0 和 278355.0 分别读回 [predict_with_generate](../support/evidence/a-predict-with-generate-20261218.md) 的三份和 [Liger](../support/evidence/a-liger-sft-20261218.md) 的一份 AdamW 状态。各用单张 RTX 4090，未验证完整续训。Liger 回放 291564.0 共享适配器并固定前缀后，39 个位置的分数均与原生一致。292841.0 共享固定概率矩阵，39 次抽样及 40 个随机数状态均一致。[Liger 自由生成](../support/evidence/cuda-unit-320155.md) 320043.0 的 40 个词元和前 39 行分数一致，320155.0 修复后用相同前缀核对末行，逐值一致。279225.0 对照第 5、10、15 步，12 条生成回复有 9 条完全一致，其中第 15 步全部一致。')]
    lines += ['', '<a id="guard-logits"></a>', '', ('[Qwen3Guard](../support/evidence/a-qwen3guard-splitkv-20261219.en.md) passed L2 in 278107.0 on one RTX 4090 with the repaired configuration. All 151,936 last-token logits matched 241899.0 bit for bit. Earlier L1 and limited L4 records stand separately. Pinned counts are unchanged.'
                  if english else '[Qwen3Guard](../support/evidence/a-qwen3guard-splitkv-20261219.md) 的单卡修复配置在 278107.0 通过 L2。原提示末位的 151,936 个值与 241899.0 逐位一致。沿用既有 L1 和限定 L4，固定版计数不变。')]
    lines += ['', ('[YuFeng-XGuard](../support/evidence/a-yufeng-same-card-20261220.en.md) passed the original same-card L2 comparison in 280946.0. All 151,936 last-token logits matched 241928.0 exactly. The repaired profile leaves the pinned counts unchanged.'
                  if english else '[YuFeng-XGuard](../support/evidence/a-yufeng-same-card-20261220.md) 在 280946.0 通过原同卡 L2 比较。末位 151,936 个值与 241928.0 逐位一致。修复配置单列，固定版计数不变。')]
    lines += ['', '<a id="ovisocr2-vision"></a>', '',
              ('[OvisOCR2](../support/evidence/f-astra3-ovisocr2-profile-20261220.en.md) passed the full-text assertion in 280211.0. All 29 visual checkpoints matched. First-step logits exceeded tolerance. L1 counts once.'
               if english else '[OvisOCR2](../support/evidence/f-astra3-ovisocr2-profile-20261220.md) 在 280211.0 通过全文断言，29 个视觉检查点全等，首步 logits 仍超差。沿用已有 L1 计数。')]
    lines += ['', '<a id="got-ocr-supplement"></a>', '',
              ('[GOT-OCR HF](../support/evidence/f-astra3-got-ocr-profile-20261218.en.md) passed the original 200-character check in 275774.0 and 275834.0. 279410.0 and 279411.0 passed the same check. All 128 top tokens matched. Layer 2 exceeded tolerance in 279411.0. In 279738.0 all 12 vision layers matched exactly, while 126 steps exceeded logits tolerance. L1 counts once.'
               if english else '[GOT-OCR HF](../support/evidence/f-astra3-got-ocr-profile-20261218.md) 在 275774.0 和 275834.0 通过原始前 200 字符断言。279410.0 与 279411.0 也通过该断言。128 步最高分词元均相同，279411.0 的视觉第 2 层超差。279738.0 的 12 个视觉层均逐值一致，仍有 126 步 logits 超差。沿用已有 L1 计数。')]
    lines += ['', '### ' + ('Pinned test records' if english else '固定版本测试记录'), '']
    lines+=['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|',
           '| CPU / host | '+str(total['cpu_host'])+(' selected original nodes' if english else ' 个选定官方节点')+' | '+LABELS['partial'][int(english)]+' | ['+('Original execution summaries' if english else '原始执行摘要')+'](#execution-results) | '+('Other official nodes' if english else '其他官方节点')+' |',
           '| NVIDIA / CUDA | '+str(total['L1'])+(' selected L1 nodes' if english else ' 个选定 L1 节点')+' | '+LABELS['partial'][int(english)]+' | ['+('Original execution summaries' if english else '原始执行摘要')+'](#execution-results) | '+('Other official nodes and current default pins' if english else '其他官方节点及当前默认固定版本')+' |',
           '| AMD / ROCm | — | '+LABELS['unverified'][int(english)]+' | — | '+('No selected nodes' if english else '尚无选定节点')+' |',
           '| Ascend | — | '+LABELS['unverified'][int(english)]+' | — | '+('No selected nodes' if english else '尚无选定节点')+' |','',
           '| '+('Test scope | Selected nodes | Device record' if english else '测试场景 | 选定节点数 | 设备记录')+' |','|---|---:|---|']
    for cat in unit['categories']:
        if cat['cpu_host']:
            scene=unit_scene(cat['id'],'cpu')
            lines.append('| `'+scene.replace('; ','`<br>`')+'`<br>'+batch_links(batches,scene,'cpu',english)+' | '+str(cat['cpu_host'])+' | CPU / host |')
        if cat['cuda']['L1']:
            scene=unit_scene(cat['id'],'cuda')
            lines.append('| `'+scene.replace('; ','`<br>`')+'`<br>'+batch_links(batches,scene,'cuda',english)+' | '+str(cat['cuda']['L1'])+' | NVIDIA / CUDA |')
    lines.extend(reviewed_c['languages'][language]['table_rows'])
    review = 'unit-review-20261206.en.md' if english else 'unit-review-20261206.md'
    lines += ['', '[' + ('December 6 review and additional CUDA nodes' if english else '12 月 6 日复核与新增 CUDA 节点')
              + '](../support/evidence/' + review + ')', '']
    for row in unit['additional_host_l1']:
        name = row['nodeid'].split('::')[-1]
        evidence = row['evidence'].removesuffix('.md') + ('.en.md' if english else '.md')
        label = ('Host L1 passed. Native comparison pending.' if english
                 else '主机 L1 通过，独立原生对照待补。')
        if 'native_junit_sha256' in row:
            label = ('Host L1 passed on both backends. Output comparison pending.' if english
                     else '主机 L1 两端均通过，尚未逐条比对输出。')
        if row['nodeid'] == 'tests/general/test_model.py::test_modelscope_hub':
            label = ('Both backends loaded the processor. Host functional case accepted. No CUDA credit.' if english
                     else '两端均成功加载处理器，计入主机功能验收。不计入 CUDA。')
        if row['nodeid'] == 'tests/general/test_dataset.py::test_dataset_info':
            label = ('Host functional case accepted on both sides. No row equivalence or CUDA claim.' if english
                     else '两端均通过原例，计入主机功能验收。未验证逐行等价，不计入 CUDA。')
        lines += [f'<a id="host-{name}"></a>', '',
                  f"[`{row['nodeid']}`](../{evidence}) · {row.get('step', row.get('run'))} · {label}", '']
    paired_pages = {r['file'].removesuffix('.json') + '.md' for r in vision_pairs().values()}
    paired_pages.update(r['file'].removesuffix('.json') + '.md' for r in versioned_vision_pairs().values())
    paired_pages.update(r['file'].removesuffix('.json') + '.md' for r in loader_vision_pairs().values())
    for record in unit['additional_cuda_l1']:
        evidence = record['evidence']
        if english and (evidence.startswith('support/evidence/cuda-unit-') or evidence in paired_pages):
            evidence = evidence.removesuffix('.md') + '.en.md'
        if english and evidence in {
            'support/evidence/f-astra3-gemma3-llm-profile-20261219.md',
            'support/evidence/a-gpt-oss-profile-313733.md',
            'support/evidence/e-astra2-mimo-profile-20261218.md',
            'support/evidence/f-astra3-megrez-omni-profile-20261218.md',
            'support/evidence/f-astra3-hunyuanocr-profile-20261218.md',
            'support/evidence/f-astra3-ui-tars-profile-20261218.md',
            'support/evidence/f-astra3-deepseek-ocr-profile-20261219.md',
            'support/evidence/f-astra3-ovis2-ordered-rms-profile-20261219.md',
            'support/evidence/f-astra3-dots-ocr-profile-20261218.md',
            'support/evidence/f-astra3-unlimited-ocr-profile-20261219.md',
            'support/evidence/f-astra3-janus-pro-cu13-profile-20261219.md',
            'support/evidence/b-astra2-internvl3-8b-profile-20261218.md',
            'support/evidence/f-astra3-qwen3-vl-profile-20261218.md',
            'support/evidence/e-astra2-chatglm4-profile-20261218.md',
            'support/evidence/e-astra2-telechat2-profile-20261219.md',
            'support/evidence/e-astra3-deepseek-r1-profile-20261217.md',
            'support/evidence/e-astra2-internlm-chat7b-profile-20261217.md',
            'support/evidence/e-astra2-internlm3-profile-20261217.md',
            'support/evidence/e-astra3-minicpm4-profile-20261217.md',
            'support/evidence/a-r1-tool-profile-313336.md',
            'support/evidence/a-lmdeploy-20261218.md',
            'support/evidence/g-astra2-qwen2-5-vl-20261218.md',
            'support/evidence/g-astra2-internvl2-20261218.md',
            'support/evidence/g-astra2-internvl25-4b-20261219.md',
            'support/evidence/b-astra2-ministral-reasoning-20261220.md',
            'support/evidence/b-astra2-ministral-instruct-20261220.md',
            'support/evidence/a-astra2-qwen25-7b-1m-20261219.md',
            'support/evidence/a-astra2-skywork-o1-20261221.md',
            'support/evidence/b-astra2-internvl3-9b-20261219.md',
            'support/evidence/g-astra2-qwen2-vl-20261218.md',
            'support/evidence/g-astra2-deepseek-vl-20261218.md',
            'support/evidence/a-hqq-20261218.md',
            'support/evidence/a-predict-with-generate-20261218.md',
            'support/evidence/a-bnb-20261218.md',
            'support/evidence/a-awq-20261218.md',
            'support/evidence/a-eval-strategy-20261218.md',
            'support/evidence/a-sampling-20261218.md',
            'support/evidence/a-epoch-20261218.md',
            'support/evidence/a-gptq-20261218.md',
            'support/evidence/a-gemma3n-20261218.md',
            'support/evidence/a-minicpmv-20261218.md',
            'support/evidence/a-mplug3-20261218.md',
            'support/evidence/a-valley-20261218.md',
            'support/evidence/a-qwen2-5-omni-20261219.md',
            'support/evidence/a-qwen2-audio-20261219.md',
            'support/evidence/a-midashenglm-20261219.md',
            'support/evidence/a-resume-only-model-20261218.md',
            'support/evidence/a-liger-sft-20261218.md',
            'support/evidence/a-llama3-20261218.md',
            'support/evidence/a-ppo-rm-20261218.md',
            'support/evidence/a-llm-transformers-4-33-20261218.md',
            'support/evidence/a-gkd-multi-turn-20261219.md',
            'support/evidence/a-keye-vl-1-5-20261219.md',
            'support/evidence/a-reranker-20261219.md',
            'support/evidence/a-qwen2-5-vl-20261219.md',
            'support/evidence/f-astra2-minicpmo-image-20261219.md',
            'support/evidence/f-astra2-minicpmv46-image-20261219.md',
            'support/evidence/f-astra2-minicpmv45-image-20261219.md',
            'support/evidence/a-minicpmv4-5-20261219.md',
            'support/evidence/a-keye-vl-20261219.md',
            'support/evidence/a-reranker2-20261219.md',
            'support/evidence/a-interns1-20261219.md',
            'support/evidence/b-internvl25-mpo-original-l1-20261210.md',
            'support/evidence/g-app-llm-20261217.md', 'support/evidence/g-dataset-stream-20261217.md',
            'support/evidence/e-reg-llm-20261217.md', 'support/evidence/e-reg-mllm-20261217.md',
        }:
            evidence = evidence.removesuffix('.md') + '.en.md'
        if english and evidence.startswith('support/evidence/e-astra2-'):
            evidence = evidence.removesuffix('.md') + '.en.md'
        if english and evidence.startswith('support/evidence/e-astra3-'):
            evidence = evidence.removesuffix('.md') + '.en.md'
        if english and evidence == 'support/evidence/e-megrez-l1-20261217.md':
            evidence = 'support/evidence/e-megrez-l1-20261217.en.md'
        if english and evidence == 'support/evidence/e-prover-v2-l1-20261217.md':
            evidence = 'support/evidence/e-prover-v2-l1-20261217.en.md'
        if english and evidence == 'support/evidence/g-youtu-20261217.md':
            evidence = 'support/evidence/g-youtu-20261217.en.md'
        if english and evidence == 'support/evidence/g-app-mllm-20261217.md':
            evidence = 'support/evidence/g-app-mllm-20261217.en.md'
        if english and evidence == 'support/evidence/g-app-audio-20261217.md':
            evidence = 'support/evidence/g-app-audio-20261217.en.md'
        if english and evidence == 'support/evidence/e-hunyuan4b-20261217.md':
            evidence = 'support/evidence/e-hunyuan4b-20261217.en.md'
        if english and evidence == 'support/evidence/a-guard-reviewed-20261217.md':
            evidence = 'support/evidence/a-guard-reviewed-20261217.en.md'
        if english and evidence == 'support/evidence/g-agent-l1-20261217.md':
            evidence = 'support/evidence/g-agent-l1-20261217.en.md'
        if english and evidence == 'support/evidence/d-reward-original32768-frozen500-20261212.md':
            evidence = 'support/evidence/d-reward-original32768-frozen500-20261212.en.md'
        if english and evidence == 'support/evidence/d-vlm-awq-original-cuda-20261210.md':
            evidence = 'support/evidence/d-vlm-awq-original-cuda-20261210.en.md'
        if english and evidence == 'support/evidence/d-awq-original-cuda-20261210.md':
            evidence = 'support/evidence/d-awq-original-cuda-20261210.en.md'
        if english and evidence == 'support/evidence/d-sglang-arc-original-cuda-20261209.md':
            evidence = 'support/evidence/d-sglang-arc-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-maxmemory-original-cuda-20261209.md':
            evidence = 'support/evidence/d-maxmemory-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-vlm-nf4-original-cuda-20261209.md':
            evidence = 'support/evidence/d-vlm-nf4-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-sglang-pair-original-cuda-20261209.md':
            evidence = 'support/evidence/d-sglang-pair-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-sglang-stream-original-cuda-20261209.md':
            evidence = 'support/evidence/d-sglang-stream-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-plain-full100-original-cuda-20261209.md':
            evidence = 'support/evidence/d-plain-full100-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-logprobs-original-cuda-20261209.md':
            evidence = 'support/evidence/d-logprobs-original-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/d-original-gpu-six-20261209.md':
            evidence = 'support/evidence/d-original-gpu-six-20261209.en.md'
        if english and evidence.split('#', 1)[0] == 'support/evidence/seven-group-unit-sync-20261209.md':
            evidence = evidence.replace('seven-group-unit-sync-20261209.md', 'seven-group-unit-sync-20261209.en.md', 1)
        if english and evidence.startswith('docs/validation-b-'):
            evidence = evidence.removesuffix('.md') + '.en.md'
        if english and evidence == 'support/evidence/a-operator-localization-20261212.md':
            evidence = 'support/evidence/a-operator-localization-20261212.en.md'
        if english and evidence == 'support/evidence/f-vision-cuda-20261209.md':
            evidence = 'support/evidence/f-vision-cuda-20261209.en.md'
        if english and evidence == 'support/evidence/c-switching-l2-bf16-cuda-20261208.md':
            evidence = 'support/evidence/c-switching-l2-bf16-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-switching-cuda-20261208.md':
            evidence = 'support/evidence/c-switching-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-part-cuda-20261208.md':
            evidence = 'support/evidence/c-part-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-extra-state-vit-cuda-20261208.md':
            evidence = 'support/evidence/c-extra-state-vit-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-peft-reload-cuda-20261208.md':
            evidence = 'support/evidence/c-peft-reload-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-neft-cuda-20261208.md':
            evidence = 'support/evidence/c-neft-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/d-infer-cli-stream-cuda-20261208.md':
            evidence = 'support/evidence/d-infer-cli-stream-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-swift-state-cuda-20261208.md':
            evidence = 'support/evidence/c-swift-state-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-swift-forward4-cuda-20261208.md':
            evidence = 'support/evidence/c-swift-forward4-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-adapter-peft-cuda-20261208.md':
            evidence = 'support/evidence/c-adapter-peft-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/c-merged-linear-cuda-20261208.md':
            evidence = 'support/evidence/c-merged-linear-cuda-20261208.en.md'
        if english and evidence == 'support/evidence/unit-review-20261206.md#nemotron':
            evidence = 'support/evidence/unit-review-20261206.en.md#nemotron'
        lines.append('- `' + record['nodeid'] + '` · ['
                     + ('Reviewed evidence' if english else '复核证据') + '](../' + evidence + ')')
        if record['evidence'] == 'support/evidence/cuda-unit-313798.md':
            lines[-1] += (' · CUDA v2 image caption accepted on the recorded profile. 306934.0 and 313798.0 matched all 318 characters. 316639.0 matched 72 language block returns in prefill. 316714.0 matched all prefill scores and 15 tokens. First decode scores differed. 317529.0 matched 15 layer 0 measurements in a separate profile.'
                          if english else ' · CUDA v2 按限定配置验收图片全文。306934.0 和 313798.0 均匹配 318 字符。316639.0 预填充的 72 个语言层返回值摘要一致。316714.0 预填充分数和 15 个词元一致，首次解码的分数不同。独立配置 317529.0 的第 0 层 15 个测点一致。')
        if record['evidence'] == 'support/evidence/cuda-unit-301155.md':
            control = json.loads((ROOT / 'support/evidence/cuda-unit-301155-native.json').read_text())
            if (control['nodeid'] != record['nodeid'] or control['exit_code'] != '0:0'
                    or control['allocated_gpu_count'] != 1 or control['numerical_credit']):
                raise ValueError('Review PaddleOCR-VL native control')
            label = 'Native control only, text differs' if english else '原生功能对照，文本有差异'
            lines[-1] += f" · {label} `{control['step']}`"
            pair = json.loads((ROOT / 'support/evidence/paddle-prefix-316020.json').read_text())
            if (pair['nodeid'] != record['nodeid'] or pair['numerical_credit'] or pair['official_rerun']
                    or pair['comparison']['matching_prefix'] != 17
                    or [r['exit_code'] for r in pair['steps']] != ['0:0', '1:0']):
                raise ValueError('Review PaddleOCR-VL prefix diagnostics')
            vision = json.loads((ROOT / 'support/evidence/paddle-vision-316278.json').read_text())
            if (vision['nodeid'] != record['nodeid'] or vision['numerical_credit'] or vision['official_rerun']
                    or vision['text_generation'] or vision['comparison']['reproduced'] != [True, True]
                    or vision['comparison']['activations']['values'][0] != 'position'):
                raise ValueError('Review PaddleOCR-VL visual diagnostics')
            lines[-1] = '<a id="paddle-316020"></a>\n\n' + lines[-1]
            lines[-1] += (' · Probe 316013.0 / 316020.0 diverged at token 18. The candidate prefix check failed. In 316285.0 / 316278.0 the first visual difference was position interpolation. In 316452.0 embeddings matched and the first LayerNorm differed. In 317167.0 normalization and QKV matched. The first mismatch was the attention output.'
                          if english else ' · 对照 316013.0 / 316020.0 在第 18 个词元分歧，候选前缀检查失败。316285.0 / 316278.0 的视觉首差在位置插值。316452.0 嵌入已对齐，首个 LayerNorm 仍有差异。317167.0 归一化和 QKV 已对齐，首差移至注意力输出。')
            matched = json.loads((ROOT / 'support/evidence/paddle-matched-328022.json').read_text())
            if (matched['exit_codes'] != [1, 1] or matched['matched_prefix'] != 27
                    or matched['token_counts'] != [27, 27] or not matched['diagnostic_only']
                    or len(matched['scores']) != 27 or not all(row['top_equal'] for row in matched['scores'])
                    or max(row['max_abs'] for row in matched['scores']) != 0.21875):
                raise ValueError('Review matched PaddleOCR-VL diagnostics')
            lines[-1] += (' · [328022.0 / 327989.0](../support/evidence/paddle-matched-328022.json) matched all 27 tokens on vLLM 0.29.0. The maximum score difference was 0.21875. Both failed the older 30-token check.'
                          if english else ' · [328022.0 / 327989.0](../support/evidence/paddle-matched-328022.json) 在 vLLM 0.29.0 下全部 27 个词元一致，最大分数差 0.21875。两端均未通过旧版 30 词元检查。')
            official = json.loads((ROOT / 'support/evidence/paddle-official-328155.json').read_text())
            if (official['node'] != record['nodeid'] or official['source_sha256'] != control['source_sha256']
                    or official['native'] != control['step'] or official['limit'] != 64
                    or official['generated'] != 30 or not official['equal_generated_ids']
                    or not official['equal_text'] or not official['worker_stopped']
                    or official['parent_and_worker_fallback'] or official['numerical_credit']):
                raise ValueError('Review PaddleOCR-VL official stopping and worker evidence')
            lines[-1] += (' · [328155.0](../support/evidence/paddle-official-328155.json) passed the official request with limit 64. All 30 tokens and the stop matched 306565.0. Both responses omitted the cat. L1 only.'
                          if english else ' · [328155.0](../support/evidence/paddle-official-328155.json) 通过上限 64 的官方请求，30 个词元和停止位置与 306565.0 一致。两端均未描述猫，仅验收 L1。')
    for record in unit['additional_cuda_l2']:
        evidence = record['evidence']
        if english and evidence.endswith('.md'):
            evidence = evidence[:-3] + '.en.md'
        lines.append('- `' + record['nodeid'] + '` · CUDA L2 · ['
                     + ('Reviewed paired evidence' if english else '双侧复核证据') + '](../' + evidence + ')')
        if record['nodeid'] == 'tests/test_align/test_template/test_tool.py::test_deepseek_r1_distill':
            suffix = '.en' if english else ''
            label = 'Jinja reply to supplied weather data · timing' if english else 'Jinja 已给天气结果的回复 · 计时'
            lines[-1] += f' · `313335.0` → `317722.0` · [{label}](../support/evidence/r1-tool-timing-322338{suffix}.md)'
        if record['nodeid'] == 'tests/test_align/test_template/test_llm.py::test_qwen3':
            suffix = '.en' if english else ''
            lines[-1] += (' · `257281.0` → `317143.0`'
                          + (' · Previous profile' if english else ' · 历史修复配置')
                          + f' [`257281.0` → `278082.0`](../support/evidence/a-astra2-qwen3-4b-profile-20261219{suffix}.md)'
                          + f' · [RoPE 313154.0](../support/evidence/cuda-unit-313154{suffix}.md)')
    for record in unit['additional_cuda_l3']:
        evidence = record['evidence']
        if english:
            evidence = evidence[:-3] + '.en.md'
        lines.append('- `' + record['nodeid'] + '` · CUDA L3 · ['
                     + ('Training and optimizer states' if english else '训练与优化器状态') + '](../' + evidence + ')')
    for record in unit['additional_cuda_l4']:
        evidence = record['evidence']
        if english:
            evidence = evidence[:-3] + '.en.md'
        lines.append('- `' + record['nodeid'] + '` · CUDA L4 · ['
                     + ('Paired inference measurements' if english else '同卡推理测量') + '](../' + evidence + ')')
    merge_file = 'b-merge-training-logits-20261223.en.md' if english else 'b-merge-training-logits-20261223.md'
    lines.append('- `tests/export/test_quant.py::test_lora_merge_export_minimal` · CUDA L3 · ['
                 + ('Two training updates and optimizer states' if english else '两步训练及优化器状态')
                 + '](../support/evidence/' + merge_file + ')')
    full_sft = 'a-full-sft-state-20261217.en.md' if english else 'a-full-sft-state-20261217.md'
    lines.append('- `tests/train/test_sft.py::test_full_sft_minimal` · CUDA L3 · ['
                 + ('One update and checkpoint readback' if english else '单步更新与检查点读回')
                 + '](../support/evidence/' + full_sft + ')')
    lines.append('  ' + ('Steps 281215.0 and 281219.0 matched initial state and inputs, with token accuracy 70/93 and 69/93. Step 281282.0 matched all 24 layer outputs with split-K disabled for biased linear forwards. The initial 6,501 out-of-tolerance gradients fell to 101 in controlled steps 281284.0 and 281288.0, with 53 zero-mask differences. The math SDPA replay 285189.0 matched all 494,032,768 gradients from 281883.0 before the optimizer step. Step 285915.0 reused those archived gradients. All 14,281,984 logits matched and all updated parameters met tolerance with matching zero positions. Step 291629.0 passed one-step training L2 with its own gradients, checkpoint save and evaluation under math SDPA.'
                          if english else '281215.0 和 281219.0 的初值和输入匹配，词元准确率为 70/93 和 69/93。281282.0 在带偏置线性层前向禁用 split-K 后对齐全部 24 层输出。281284.0 和 281288.0 的受控对照中，超差梯度值由 6501 个降至 101 个，零值位置仍相差 53 处。数学 SDPA 回放 285189.0 在更新前与 281883.0 的 494,032,768 个梯度值逐值一致。285915.0 使用归档梯度，14,281,984 个 logits 完全一致，更新参数均在容差内且零值位置一致。291629.0 在数学 SDPA 下使用自身反向梯度，完成更新、保存和评估，通过单步训练 L2。'))
    topk_file = 'c-topk4-cuda-20261208.en.md' if english else 'c-topk4-cuda-20261208.md'
    lines += ['<a id="c-topk4-cuda-20261208"></a>', '', '### ' + ('Group C: four top-k CUDA output-device cases' if english else 'C 组：4 项 top-k CUDA 输出设备配置'), '', ('Four original assertions pass under the CUDA device fixture on independent PyTorch and Jittor, with matching outputs and zero Jittor fallback. Assembly remains on CPU before the output transfer to CUDA. No GPU-only assembly or L4 claim. The other C GPU candidates remain open. ' if english else '独立 PyTorch 与 Jittor 在 CUDA 设备夹具下均通过四项原断言，输出对照一致且 Jittor fallback 为零。组装仍在 CPU 完成后输出到 CUDA，不宣称内部全 GPU 或 L4 通过。其余 C 组 GPU 候选继续开放。') + '[' + ('Configuration and evidence' if english else '配置与证据') + '](../support/evidence/' + topk_file + ')', '']
    merged_file = 'c-merged-linear-cuda-20261208.en.md' if english else 'c-merged-linear-cuda-20261208.md'
    lines += ['<a id="c-merged-linear-cuda-20261208"></a>', '', '### ' + ('Group C: MergedLinear configured CUDA functional pass' if english else 'C 组：MergedLinear CUDA 配置功能通过'), '', ('Independent PyTorch and Jittor pass the activation/deactivation/reactivation and merge assertions with CUDA operands. Jittor fallback is zero. Original L1 is retained; controlled shared-initialization L2 is accepted below. Performance is not claimed; other C candidates remain open. ' if english else '独立 PyTorch 与 Jittor 均通过激活、停用、重启与合并原断言，操作数为 CUDA，Jittor fallback 为零。原L1保留，共享初始化的受控L2在下文通过；不扩展性能结论，C组其余缺项继续开放。') + '[' + ('Configuration and evidence' if english else '配置与证据') + '](../support/evidence/' + merged_file + ')', '']
    extra_file = 'c-adapter-peft-cuda-20261208.en.md' if english else 'c-adapter-peft-cuda-20261208.md'
    lines += ['<a id="c-adapter-peft-cuda-20261208"></a>', '', '### ' + ('Group C: Adapter and PEFT configured CUDA functional passes' if english else 'C 组：Adapter 与 PEFT CUDA 配置功能通过'), '', ('Both independent backends pass the original CUDA assertions; zero Jittor fallback. Original L1 retained. Adapter forward L2 is accepted below; PEFT LoRA numerical scope remains open. ' if english else '独立双后端均通过 CUDA 原断言，Jittor fallback 为零。保留原L1；Adapter前向L2在下文通过，PEFT LoRA数值缺项继续开放。') + '[' + ('Configuration and evidence' if english else '配置与证据') + '](../support/evidence/' + extra_file + ')', '']
    forward_file = 'c-swift-forward4-l2-cuda-20261208.en.md' if english else 'c-swift-forward4-l2-cuda-20261208.md'
    lines += ['<a id="c-swift-forward4-cuda-20261208"></a>', '', '### ' + ('Group C: four Swift configured CUDA forward passes' if english else 'C 组：四项 Swift CUDA 配置前向通过'), '', ('Both backends pass original CUDA assertions with zero Jittor fallback. The controlled shared-initialization comparison passes L1/L2; previous independently initialized results remain in the historical evidence. ' if english else '两后端均通过原 CUDA 断言，Jittor fallback 为零。共享初始化的受控对照已通过 L1/L2；此前各自初始化的记录保留。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + forward_file + ')', '']
    d_file = 'd-infer-cli-stream-cuda-20261208.en.md' if english else 'd-infer-cli-stream-cuda-20261208.md'
    lines += ['<a id="d-infer-cli-stream-cuda-20261208"></a>', '', '### ' + ('Group D: CLI and multimodal CUDA functional L1' if english else 'D 组：CLI 与多模态 CUDA 功能 L1'), '', ('Four original nodes pass on native and Jittor with CUDA parameters/logits and zero Jittor fallback: both CLI templates, text streaming, and non-streaming text/image requests. Private fixture and generation-boundary conditions remain explicit; default pins and L2 are not certified. The stream original consumes text only. ' if english else '四条原节点的原生与 Jittor 功能侧通过：两种 CLI 模板、文本流及非流式文本/图像请求，参数和 logits 在 CUDA，Jittor fallback 为零。私有 fixture/生成边界条件保留；默认依赖与 L2 仍未验。流式原例只消费文本。') + '[' + ('Configuration and evidence' if english else '配置与证据') + '](../support/evidence/' + d_file + ')', '']
    minimind_file = 'd-minimind2-original-l2-20261211.en.md' if english else 'd-minimind2-original-l2-20261211.md'
    lines += ['<a id="d-minimind2-original-l2-20261211"></a>', '', '### ' + ('Group D: MiniMind2 original frozen-prompt L2' if english else 'D 组：MiniMind2 原冻结提示完整 L2'), '', ('Original pytest L1 is reused from Native242260.0/Jittor243323.0. Candidate255838.1 on one RTX4090 matches all6400 logits of the original25-token FP16 prompt bitwise to Native242345.0, with zero fallback and unchanged0.01/0.01 budget. All57 SiLU CUDA guards pass. The task-private RMS/SiLU/official-Flash configuration is recorded; L3 is inapplicable and no L4 or default-installation claim is added. ' if english else '复用 Native242260.0/Jittor243323.0 的原 pytest L1。候选255838.1在单张RTX4090上完成原25token FP16提示，6400个logits与Native242345.0逐位一致，fallback0，原0.01/0.01预算不变；57项SiLU CUDA门禁均通过。保留任务私有RMS/SiLU/官方Flash配置边界；L3不适用，不新增L4或默认安装信用。') + '[' + ('Evidence' if english else '验收证据') + '](../support/evidence/' + minimind_file + ')', '']
    qwen_file = 'd-qwen15-original-l2-20261211.en.md' if english else 'd-qwen15-original-l2-20261211.md'
    lines += ['<a id="d-qwen15-original-l2-20261211"></a>', '', '### ' + ('Group D: Qwen1.5 GPTQ original two-prompt L2' if english else 'D 组：Qwen1.5 GPTQ 原两提示完整 L2'), '', ('Original pytest L1 Native242461.0/Jittor244340.0 is retained. Candidate255918.0 on one RTX4090 matches both151936-logit arrays bitwise to Native244952.0; zero fallback,168 genuine GPTQ layers,48 official Flash calls and57 SiLU guards pass. Original0.01/0.01 budget and task-private mean/rsqrt/RMS/SiLU/Flash configuration retained; no L3/L4 or default-install claim. ' if english else '复用原pytest L1 Native242461.0/Jittor244340.0。候选255918.0在单张RTX4090上完成原两提示，两组各151936个logits均逐位同Native244952.0；fallback0，168个真实GPTQ层、48次官方Flash调用，57项SiLU门禁通过。原0.01/0.01预算及私有mean/rsqrt/RMS/SiLU/Flash条件保留；不新增L3/L4或默认安装信用。') + '[' + ('Evidence' if english else '验收证据') + '](../support/evidence/' + qwen_file + ')', '']
    reward_file = 'd-reward-gptq-fixed-500-20261208.en.md' if english else 'd-reward-gptq-fixed-500-20261208.md'
    lines += ['<a id="d-reward-gptq-fixed-500-20261208"></a>', '', '### ' + ('Group D: bounded 8192 Reward GPTQ artifact L2' if english else 'D 组：限定8192的Reward GPTQ产物L2'), '', ('The bounded 8192 export passes its functional L1 and unchanged frozen 500-pair quality budget; this does not certify the original 32768 profile. Private branch and loader conditions apply; old failure retained, no duplicate L1 count, no default-pin or performance certification. ' if english else '限定8192产物通过该配置功能L1与原冻结500对质量预算；不覆盖原32768配置。保留私有分支、加载器条件及旧失败；不重复增加 L1 计数，不外推默认版本或性能。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + reward_file + ')', '']
    reward_pass_file = 'd-reward-original32768-frozen500-20261212.en.md' if english else 'd-reward-original32768-frozen500-20261212.md'
    lines += [
        '<a id="d-reward-original32768-frozen500-20261212"></a>', '',
        '### ' + ('Group D: original 32768 Reward export and frozen500 acceptance'
                  if english else 'D 组：Reward原32768完整导出与冻结500验收'), '',
        ('Original 32768/256 export 257117.0 and independent artifact evaluation 257117.1 pass on one RTX 4090 each. '
         'All 144 full-length forwards complete with zero fallback. All 531 tensor payloads, including all 480 quantization arrays, '
         'match Native; both complete 500-pair score files have the same SHA. Accuracy is 0.714, delta 0, bootstrap interval [0,0], '
         'and Spearman 1.0 under the unchanged budget. Archive transfer 257117.2 uses zero GPUs; qh00 independently verifies '
         'all members and recomputes metrics. D has 20/20 applicable GPU nodes accepted; five CPU-only nodes are retained without '
         'retesting. Recorded private-core/SLEEF/Efficient-Attention prerequisites apply; no default-installation or L4 claim. '
         if english else
         '原32768/256完整导出257117.0及独立产物评测257117.1各用单张RTX4090通过；144次完整长度前向，fallback0。'
         '531份张量载荷（含全部480份量化数组）同Native，两份500对完整评分文件SHA相同；准确率0.714、差值0、'
         'bootstrap区间[0,0]、Spearman1.0，原预算不变。归档传输257117.2用卡0，qh00另行回读全部成员并重算指标。'
         'D组20/20适用GPU项完成；5个CPU-only项保留不补测。适用记录的私有核心/SLEEF/Efficient Attention前置，'
         '不外推默认安装或L4。')
        + '[' + ('Evidence' if english else '验收证据') + '](../support/evidence/' + reward_pass_file + ')', '',
    ]
    reward_original_file = 'd-reward-original32768-functional-quality-20261210.en.md' if english else 'd-reward-original32768-functional-quality-20261210.md'
    lines += ['<a id="d-reward-original32768-20261210"></a>', '', '### ' + ('Group D: historical original32768 functional pass and quality failure' if english else 'D 组历史记录：Reward原32768功能通过与质量失败'), '', ('Native251902.0 and candidate253822.0 pass the unchanged 32768/256 export on one RTX4090 each. Independent frozen500 evaluation254034.0 fails: delta-0.006, CI[-0.028,0.016], below the unchanged lower bound-0.02. The 8192 pass remains separate; no additional full-node, default-install or performance credit. ' if english else 'Native251902.0与候选253822.0各用一张RTX4090通过未修改32768/256完整导出。独立冻结500评测254034.0失败：差值-0.006，CI[-0.028,0.016]，低于原下界-0.02。8192通过记录单列；不新增完整节点、默认安装或性能验收。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + reward_original_file + ')', '']
    d_maxmemory_file = 'd-maxmemory-original-cuda-20261209.en.md' if english else 'd-maxmemory-original-cuda-20261209.md'
    lines += ['<a id="d-maxmemory-original-cuda-20261209"></a>', '', '### ' + ('Group D: original MaxMemory CUDA interaction' if english else 'D 组：原官方MaxMemory CUDA交互'), '', ('Native251944.0 and candidate251944.1 complete unchanged original CLI generation with two visible RTX4090 GPUs. All model parameters/forwards remain on logicalcuda:0 under the original sequential mapper; candidate fallback0. This is not a50GB hardware or distributed-compute claim. ' if english else '原函数Native251944.0与候选251944.1完整交互通过，实配两张RTX4090。原sequential映射将模型参数/前向放逻辑cuda:0，候选fallback0；不代表50GB物理显存或两卡分布计算。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_maxmemory_file + ')', '']
    d_nf4_file = 'd-vlm-nf4-original-cuda-20261209.en.md' if english else 'd-vlm-nf4-original-cuda-20261209.md'
    lines += ['<a id="d-vlm-nf4-original-cuda-20261209"></a>', '', '### ' + ('Group D: repaired original NF4 CUDA export' if english else 'D 组：修复后的原官方NF4 CUDA导出'), '', ('Original251853.1 passes with196actual CUDA NF4 conversions and complete1710-entry persisted state, fallback0. The private native serialization patch and16executed regressions are recorded; inference quality, numerical parity and default pins remain unverified. ' if english else '原函数251853.1通过，196次真实CUDA NF4量化、1710项完整持久状态、fallback0。记录私有原生序列化补丁及16项实际回归；不计推理质量、独立数值对齐或默认依赖通过。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_nf4_file + ')', '']
    d_sglang_pair_file = 'd-sglang-pair-original-cuda-20261209.en.md' if english else 'd-sglang-pair-original-cuda-20261209.md'
    lines += ['<a id="d-sglang-pair-original-cuda-20261209"></a>', '', '### ' + ('Group D: original SGLang interactive and full-batch CUDA' if english else 'D 组：SGLang交互与完整批量原官方CUDA'), '', ('Both originals pass: CLI Hello returns a nonempty greeting; the batch original completes20requests twice. Actual170BF16 CUDA parameters/logits and worker fallback0; factual quality, independent numerical parity and default pins remain unverified. ' if english else '两条原函数通过：原CLI Hello得到非空问候，原批量20请求完整执行两次。170个BF16参数和实际logits在CUDA、worker fallback0；不计事实质量、独立数值对齐或默认依赖通过。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_sglang_pair_file + ')', '']
    d_sglang_file = 'd-sglang-stream-original-cuda-20261209.en.md' if english else 'd-sglang-stream-original-cuda-20261209.md'
    lines += ['<a id="d-sglang-stream-original-cuda-20261209"></a>', '', '### ' + ('Group D: original SGLang streaming CUDA function' if english else 'D 组：SGLang原流式CUDA函数'), '', ('Native original reused; candidate original passes at251750.0 with170BF16 CUDA parameters, actual CUDA logits and worker fallback0. No nonempty-content, independent numerical-parity or default-pin credit. ' if english else '复用原生原例；候选251750.0原函数通过，170个BF16参数和实际logits在CUDA、worker fallback0。不计非空内容、独立数值对齐或默认依赖通过。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_sglang_file + ')', '']
    d_full_file = 'd-plain-full100-original-cuda-20261209.en.md' if english else 'd-plain-full100-original-cuda-20261209.md'
    lines += ['<a id="d-plain-full100-original-cuda-20261209"></a>', '', '### ' + ('Group D: original full100-request CUDA inference' if english else 'D 组：完整100请求原官方CUDA推理'), '', ('The unchanged original passes at251668.3:100 meaningful materialized replies,339BF16 CUDA parameters/logits and fallback0. Adds one L1 node; independent numerical parity remains unmeasured. ' if english else '原函数在251668.3通过：100条有效物化回复，339个BF16参数/logits在CUDA，fallback0。新增一项L1，独立数值对齐未测。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_full_file + ')', '']
    lines += [('[Qwen-VL-Chat](../support/evidence/cuda-unit-313979.en.md) · CUDA v2 covers turn one from 299802.0 and the corrected image turn from 324833.0. '
               'Both answers matched native 295410.0. The original image answer failed the quality check. No pytest rerun or tensor-level claim.'
               if english else '[Qwen-VL-Chat](../support/evidence/cuda-unit-313979.md) · CUDA v2 限定验收 299802.0 首轮和 324833.0 修复后的图片轮。'
               '两轮回复均与原生 295410.0 一致。旧图片回复未通过质量检查，未重跑 pytest，不声明逐张量对齐。'), '']
    lines += [('[Qwen2-VL pretraining](../support/evidence/pt-vision-pair-318038.json) · Step 318038.0 on one RTX 4090 compared the first vision block with and without input gradients at the frozen projection. The first difference was in LayerNorm, with 527,756 of 1,884,160 values differing by at most 1.431 × 10⁻⁶. The cached kernels use different reduction orders. Runtime dispatch remains unverified. No training update or acceptance credit.'
               if english else '[Qwen2-VL 预训练](../support/evidence/pt-vision-pair-318038.json) · 318038.0 在单张 RTX 4090 上对比冻结投影开启和关闭输入梯度时的首个视觉块。首差出现在 LayerNorm，1,884,160 个值中有 527,756 个不同，最大绝对差约 1.431 × 10⁻⁶。两份缓存内核的归约次序不同，实际调用路径待核。未更新参数，不计入通过数。'), '']
    lines += [('[Transformers deployment](../support/evidence/transformers-dataset-318977.json) · Native 318977.0 and [Jittor 325739.0](../support/evidence/cuda-unit-325739.en.md) each returned choices for all 1,000 requests. First-choice text was empty or missing in 514 and 523 responses respectively. The original test prints the response count. This check does not measure answer quality.'
               if english else '[Transformers 部署](../support/evidence/transformers-dataset-318977.json) · 原生 318977.0 与 [Jittor 325739.0](../support/evidence/cuda-unit-325739.md) 各 1,000 条响应均包含候选项。首候选文本为空或缺失的分别有 514 和 523 条。原例打印响应数量，未评估答案质量。'), '']
    lines += [('[LMDeploy batch deployment](../support/evidence/cuda-unit-318900.en.md) · '
               'Native 311470.0 and Jittor 318900.0 each returned 1,000 responses with choices. '
               'In supplementary runs 326460.0 and 326475.0, 558 and 556 first choices were empty. '
               'Each backend reported 257 tokens for 13 responses despite the requested 256. Only response-count functionality is credited.'
               if english else '[LMDeploy 批量部署](../support/evidence/cuda-unit-318900.md) · '
               '原生 311470.0 和 Jittor 318900.0 各返回 1,000 条带候选的响应。补采 326460.0 和 326475.0 的首候选分别有 558 和 556 条为空。'
               '两端各有 13 条报告 257 个生成词元，超过请求的 256。仅验收批量响应数量功能。'), '']
    lines += [('[Batch deployment](../support/evidence/dataset-vllm-pairs-324807.json) passed for Swift vLLM (306505.0 and 306982.0) and direct vLLM (306504.0 and 324807.0). All four runs printed 1,000, with HTTP 200 and nonempty choices for every request. Each candidate used the guarded eager worker. This covers the batch API only. Native 306504.0 logged EngineDeadError during shutdown after all responses.'
               if english else '[批量部署](../support/evidence/dataset-vllm-pairs-324807.json)在 Swift vLLM（306505.0、306982.0）和直启 vLLM（306504.0、324807.0）两条路径通过。四次均打印 1000，每条请求均返回 HTTP 200 和非空 choices。候选端采用逐次检查回退的 eager 配置。验收仅覆盖批量接口。原生 306504.0 在全部回复完成后的关停阶段记录 EngineDeadError。'), '']
    lines += [('[Qwen2 dataset deployment](../support/evidence/dataset-usage-306982.json) served 1,000 requests per run. '
               'Both reported 154,531 prompt tokens. Native 306505.0 reported 29,937 generated tokens and Jittor 306982.0 reported 29,098. '
               'The logs lack per-request answers. Attention and sampling backends differed. Functional evidence only.'
               if english else '[Qwen2 数据集部署](../support/evidence/dataset-usage-306982.json)两端各完成 1,000 个请求，提示词元总数均为 154,531。'
               '原生 306505.0 生成 29,937 个词元，Jittor 306982.0 生成 29,098 个。日志缺逐条回复，注意力和采样后端也不同。仅计功能证据。'), '']
    lines += [('[Qwen2-7B distributed inference](../support/evidence/qwen2-distributed-inference-330269.json) · Each distributed run used four RTX 4090 GPUs. For test_dataset_ddp at batch size 64, native 329265.0 ran out of memory on rank 1. At 16, native 329689.0 returned all 1,000 responses and candidate 329734.0 timed out after 90 minutes. For test_dataset_mp_ddp, native 328759.0 completed both 500-request shards. Candidate 329538.0 failed during cross-device concatenation and 329651.0 timed out after 60 minutes. The candidate logs contain no complete shard. Single-GPU diagnostic 330269.0 matched the first 16 prompts and labels and returned from 34 forward calls before the time limit. Neither test is accepted.'
               if english else '[Qwen2-7B 分布式推理](../support/evidence/qwen2-distributed-inference-330269.json) · 各次分布式运行均使用四张 RTX 4090。test_dataset_ddp 原生 329265.0 在批量 64 时第 1 号进程显存不足。限定批量 16 后，原生 329689.0 返回全部 1,000 条，候选 329734.0 在 90 分钟后超时。test_dataset_mp_ddp 原生 328759.0 完成两个各 500 条的分片。候选 329538.0 跨卡拼接失败，329651.0 在 60 分钟后超时。两项候选日志均无完整分片记录。单卡诊断 330269.0 核对了前 16 条提示词和标签，限时内完成 34 次前向调用。两项均未验收。'), '']
    lines += ['', '<a id="qwen2-test-vllm-origin-306856"></a>', '',
              ('[Qwen2 direct vLLM server](../support/evidence/cuda-unit-306856.en.md) · Official steps 274249.0 and 306856.0 passed CUDA L1 for model discovery and both request modes. Supplementary steps 327566.0 and 329965.0 matched all 42 selected tokens and log probabilities, with one tie reordered in the top five. Both returned 28622 instead of 28782. The test asserts neither arithmetic accuracy nor cross-backend probability equality.'
               if english else '[Qwen2 直接启动 vLLM](../support/evidence/cuda-unit-306856.md) · 274249.0 与 306856.0 的官方原例通过 CUDA L1。模型发现、普通及流式请求均成功。限定补验 327566.0 与 329965.0 的 42 个所选词元和概率相同，一处前五候选同分换序。 两端均答 28622，正确值为 28782。原例未断言算术或跨端概率一致性。')]
    lines += ['', '<a id="qwen2-test-vllm-306867"></a>', '',
              ('[Qwen2 Swift vLLM deployment](../support/evidence/cuda-unit-306867.en.md) · Official steps 274132.0 and 306867.0 passed CUDA L1 for model discovery and both request modes. All 42 selected tokens matched. Log probabilities and top-five order differed. L2 remains unverified. Both returned 28622 instead of 28782. The test asserts neither arithmetic accuracy nor cross-backend probability equality.'
               if english else '[Qwen2 Swift vLLM 部署](../support/evidence/cuda-unit-306867.md) · 274132.0 与 306867.0 的官方原例通过 CUDA L1。模型发现、普通及流式请求均成功，42 个所选词元一致。概率数值和前五顺序存在差异，未授予 L2。 两端均答 28622，正确值为 28782。原例未断言算术或跨端概率一致性。')]
    lines += [('[Qwen2 deployment scores](../support/evidence/deploy-logprobs-274132.json) compare native 274132.0 with Jittor eager 306867.0 using retained logs. All 21 tokens including the end token matched in each mode. Selected log probabilities matched exactly at 6 positions without streaming and 2 with streaming. Maximum absolute differences were 0.031574 and 0.057778 respectively. The ordered top five matched at 19 positions in each mode. Both backends returned 28622 for 123 × 234. The correct result is 28782. The test did not assert arithmetic correctness. Direct server runs 274249.0 and 306856.0 did not print probabilities. Only functional results are credited.' if english else '[Qwen2 部署概率对照](../support/evidence/deploy-logprobs-274132.json)复用原生 274132.0 与 Jittor eager 306867.0 的日志。普通和流式各 21 个词元（含结束符）均相同。所选词元的 logprob 分别有 6 个和 2 个完全一致，最大绝对差分别为 0.031574 和 0.057778。两种请求各有 19 个位置的前五候选顺序一致。两端都将 123 × 234 答成 28622，正确值为 28782。原例未断言算术结果。直接启动服务的 274249.0 和 306856.0 未打印概率。仅登记功能结果。'), '']
    lines += [('[Relative log probabilities](../support/evidence/deploy-logprob-gaps-306867.json) differed from the first token. '
               'In each mode, 19 of 21 positions ruled out a common additive shift followed by FP32 rounding. '
               'At position 17 both backends ranked the incorrect digit 6 first and the correct digit 7 third. '
               'The logs show different attention and sampling backends, but do not isolate the cause.'
               if english else '[候选词元间的对数概率差](../support/evidence/deploy-logprob-gaps-306867.json)从首个词元起就不同。'
               '普通和流式请求各有 19/21 个位置无法用统一偏移和最终 FP32 舍入解释。'
               '第 17 个位置两端均把错误数字 6 排在第一，正确数字 7 排在第三。两端注意力与采样后端不同，现有日志不足以确定原因。'), '']
    lines += [('[Direct server diagnostics](../support/evidence/deploy-probabilities-326423.json) · '
               'Native 326422.0 and Jittor 326423.0 each reproduced all 42 rows from their respective Swift runs. '
               'Native control 326428.0 used eager execution, Triton attention and built-in sampling. '
               'Against 306867.0 the maximum selected log probability difference was 0.056635. Three top-five rankings still differed.'
               if english else '[直启服务补采](../support/evidence/deploy-probabilities-326423.json) · '
               '原生 326422.0 和 Jittor 326423.0 各自复现了同后端 Swift 的全部 42 行概率记录。'
               '原生对照 326428.0 启用 eager、Triton 注意力和内置采样后，与 306867.0 所选对数概率最大绝对差为 0.056635，前五候选顺序仍有 3 处不同。'), '']
    lines += [('[Regular and streaming requests on each backend](../support/evidence/deploy-request-modes-306867.json) '
               'returned the same 21 tokens. Relative scores ruled out a common shift followed by FP32 rounding at '
               '20 positions on native PyTorch and 18 on Jittor, including the first position on both. '
               'The streaming request also set `top_k=20` and `top_p=0.8`, so this comparison cannot isolate the effect of streaming.'
               if english else '[同一后端的普通与流式请求](../support/evidence/deploy-request-modes-306867.json)返回的 21 个词元均一致。'
               '原生 PyTorch 有 20 个位置、Jittor 有 18 个位置的相对分数无法用统一偏移和最终 FP32 舍入解释，均包含首位。'
               '流式请求还指定了 `top_k=20` 和 `top_p=0.8`，因此无法单独判断流式输出的影响。'), '']
    lines += [('[Qwen2-VL padding comparison](../support/evidence/padding-mllm-282726.json) '
               'counts identical responses across five pairs of inference settings, each with 20 examples. '
               'Native pytest passed in 282726.0 with counts of 17, 15, 17, 16 and 16. '
               'Jittor 283017.0 crashed during inference after saving the left-padding checkpoint. '
               'Four separate runs using the left and right checkpoints yielded 16, 18, 18, 16 and 18 matches. '
               'These counts measure consistency within each backend. The [complete Jittor pytest 325251.0](../support/evidence/cuda-unit-325251.en.md) subsequently passed with counts of 14, 15, 20, 15 and 14. Numerical parity remains unverified.'
               if english else '[Qwen2-VL 填充方式对照](../support/evidence/padding-mllm-282726.json)按原例顺序统计五组推理设置之间的回复一致数，每组 20 条。'
               '原生 282726.0 通过 pytest，一致数为 17、15、17、16、16。Jittor 283017.0 保存左填充检查点后在推理时崩溃。'
               '复用左右填充检查点的四次独立推理得到 16、18、18、16、18。'
               '这些计数衡量各后端内部的回复一致性。[Jittor 完整 pytest 325251.0](../support/evidence/cuda-unit-325251.md) 后续通过，一致数为 14、15、20、15、14。跨后端数值对齐仍待验证。'), '']
    lines += [('[Padding checkpoint comparison](../support/evidence/padding-mllm-deltas-283471.json) · All four step-124 adapters used seed 42. '
               'Across 196 LoRA updates, cosine similarity between left and right padding was 0.9753 for PyTorch and 0.9750 for Jittor. '
               'With padding matched across backends, it was 0.0152 for both sides. '
               'The saved weights differed before inference. The printed 147-token example and labels matched across runs. The full first batch was not recorded. '
               'Both isolated CPU constructors produced identical initial A matrices for all 196 modules. The original training-time initialization remains unverified.'
               if english else '[填充方式与检查点对照](../support/evidence/padding-mllm-deltas-283471.json) · 四份第 124 步检查点的种子均为 42。'
               '合并比较 196 个 LoRA 权重增量，左右填充间的余弦相似度在 PyTorch 为 0.9753，在 Jittor 为 0.9750。'
               '固定填充方向跨后端比较，左右两组均为 0.0152。推理前保存的权重已出现差异。四次训练打印的 147 个词元及标签一致，未记录完整首批。'
               '两端独立 CPU 构造的 196 个初始 A 矩阵逐位一致，实际训练时的初始化仍待核对。'), '']
    lines += [('[Padding updates](../support/evidence/padding-mllm-updates-283471.json) · For each padding side all 392 Jittor LoRA tensors changed between steps 100 and 124. '
               'At step 124 each of the 196 A matrices on each side differed from its PyTorch counterpart by at least 0.02328 in one coordinate. '
               'This exceeds the conditional shared-start bound of 0.01352 under ideal AdamW with cosine decay. The inference crash remains unresolved.'
               if english else '[填充训练更新](../support/evidence/padding-mllm-updates-283471.json) · 从第 100 步到第 124 步，左右填充各有 392 个 Jittor LoRA 张量发生变化。'
               '第 124 步每侧的 196 个 A 矩阵各有至少一个坐标与 PyTorch 相差 0.02328 以上，超过相同初值、理想 AdamW 和余弦学习率假设下的差异上界 0.01352。推理崩溃仍未解决。'), '']
    lines += [('[Qwen2-VL initialization](../support/evidence/padding-mllm-meta-283471.json) · With the model structure included, PEFT created the same 196 modules in the same order, but every initial LoRA A matrix differed. '
               'On Jittor, constructing just the visual Conv3d on CPU reproduced the random state after model construction and the first A matrix. PyTorch kept this weight on meta and preserved the random state. '
               'This offline comparison does not establish the cause of the inference crash.'
               if english else '[Qwen2-VL 初始化对照](../support/evidence/padding-mllm-meta-283471.json) · 加入模型结构后，PEFT 在两端按相同顺序创建了 196 个模块，但全部 LoRA A 初始矩阵均有差异。'
               'Jittor 单独在 CPU 构造视觉 Conv3d 就复现了构造完整模型结构后的随机状态和首个 A 矩阵。PyTorch 将该权重保留在 meta 设备，随机状态未变。'
               '这项离线对照无法确定推理崩溃的原因。'), '']
    d_probability_file = 'd-logprobs-original-cuda-20261209.en.md' if english else 'd-logprobs-original-cuda-20261209.md'
    lines += ['<a id="d-logprobs-original-cuda-20261209"></a>', '', '### ' + ('Group D: two original logprobs CUDA functions' if english else 'D 组：两条 logprobs CUDA 原函数'), '', ('Both originals pass with native references reused;339BF16 candidate parameters/logits are CUDA, fallback0. All2067 returned probability scalars are finite with two top candidates per token. This adds two L1 nodes, without independent probability-parity or performance credit. ' if english else '复用原生参考，两条候选原函数通过；339个BF16参数/logits在CUDA，fallback0。返回2067个概率标量均有限，每token两个top候选。本批新增两项L1，不计独立概率数值对齐或性能通过。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + d_probability_file + ')', '']
    d_native_file = 'd-logprobs-native-cuda-20261208.en.md' if english else 'd-logprobs-native-cuda-20261208.md'
    lines += ['<a id="d-logprobs-native-cuda-20261208"></a>', '', '### ' + ('Group D: native logprobs reference stage' if english else 'D 组：logprobs 原生参考阶段'), '', ('Earlier native-only reference stage; candidate originals and returned probability fields are now covered by the December9record above. This historical section itself adds no count. ' if english else '此前原生参考阶段；候选原函数与返回概率字段现已由上方12月9日记录补齐。本历史段落本身不增加计数。') + '[' + ('Configuration and evidence' if english else '限定配置与证据') + '](../support/evidence/' + d_native_file + ')', '']
    state_file = 'c-swift-state-cuda-20261208.en.md' if english else 'c-swift-state-cuda-20261208.md'
    lines += ['<a id="c-swift-state-cuda-20261208"></a>', '', '### ' + ('Group C: five Swift serialization/reload CUDA originals' if english else 'C 组：五项 Swift 保存重载 CUDA 原例'), '', ('Five paired L1 original passes with zero candidate fallback. Numerical scope and weak original control-flow assertions are documented; BF16 L1 is now accepted below; independent BF16 L2 remains open. ' if english else '五项双端 L1 原例通过，候选 fallback 为零。数值范围及原控制流断言限制见证据；BF16 L1 已在下文通过，独立BF16 L2继续开放。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + state_file + ')', '']
    neft_file = 'c-neft-cuda-20261208.en.md' if english else 'c-neft-cuda-20261208.md'
    lines += ['<a id="c-neft-cuda-20261208"></a>', '', '### ' + ('Group C: NEFT and NEFT-LoRA CUDA functional passes' if english else 'C 组：NEFT 与 NEFT-LoRA CUDA 功能通过'), '', ('Both independent backends pass original CUDA assertions, with zero candidate fallback. Bounded L1 evidence; raw cross-backend output parity remains unestablished. ' if english else '独立双后端均通过原 CUDA 断言，候选 fallback 为零。限定 L1 功能证据；尚未建立跨框架逐值输出对齐。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + neft_file + ')', '']
    peft_file = 'c-peft-reload-cuda-20261208.en.md' if english else 'c-peft-reload-cuda-20261208.md'
    lines += ['<a id="c-peft-reload-cuda-20261208"></a>', '', '### ' + ('Group C: PEFT reload, AdaLoRA and dtype CUDA originals' if english else 'C 组：PEFT 重载、AdaLoRA 与 dtype CUDA 原例'), '', ('Three paired original L1 passes with CUDA comparison operands and zero candidate fallback. Raw cross-backend numerical alignment is not claimed. ' if english else '三项双端原例 L1 通过，比较操作数为 CUDA，候选 fallback 为零。不宣称独立跨框架逐值对齐。') + '[' + ('Evidence' if english else '证据') + '](../support/evidence/' + peft_file + ')', '']
    extra_vit_file = 'c-extra-state-vit-cuda-20261208.en.md' if english else 'c-extra-state-vit-cuda-20261208.md'
    lines += ['<a id="c-extra-state-vit-cuda-20261208"></a>', '', '### ' + ('Group C: extra state and ViT CUDA originals' if english else 'C 组：Extra-state 与 ViT CUDA 原例'), '', ('Three paired original L1 passes, CUDA comparisons and zero candidate fallback. Two extra-state classifier L2 checks are now accepted below; ViT TF32-off L2 is accepted below; earlier default-precision failures remain. ' if english else '三项双端原例 L1 通过，CUDA 比较、候选 fallback 为零。下文新增两项 extra-state classifier L2 通过；ViT关闭TF32的L2在下文通过；旧默认精度失败保留。') + '[Evidence / 证据](../support/evidence/' + extra_vit_file + ')', '']
    part_file = 'c-part-cuda-20261208.en.md' if english else 'c-part-cuda-20261208.md'
    lines += ['<a id="c-part-cuda-20261208"></a>', '', '### ' + ('Group C: Part CUDA original' if english else 'C 组：Part CUDA 原例'), '', ('Paired L1 with original meta restoration and CUDA comparisons; independent L2 and runtime publication remain open. ' if english else '双端 L1 通过，保留原 meta 恢复及 CUDA 比较；独立 L2 和运行时公开落地仍未完成。') + '[Evidence / 证据](../support/evidence/' + part_file + ')', '']
    switching_file = 'c-switching-cuda-20261208.en.md' if english else 'c-switching-cuda-20261208.md'
    lines += ['<a id="c-switching-cuda-20261208"></a>', '', '### ' + ('Group C: multi-adapter switching CUDA original' if english else 'C 组：多适配器切换 CUDA 原例'), '', ('Paired L1 with original meta offload and two CUDA comparisons; default thread scope. Independent switching L2 is accepted below; runtime publication remains open. ' if english else '双端 L1 通过，保留原 meta 卸载及两次 CUDA 比较，覆盖默认线程配置；独立切换L2在下文通过，运行时公开落地未完成。') + '[Evidence / 证据](../support/evidence/' + switching_file + ')', '']
    extra_l2_file = 'c-extra-state2-l2-cuda-20261208.en.md' if english else 'c-extra-state2-l2-cuda-20261208.md'
    lines += ['<a id="c-extra-state2-l2-cuda-20261208"></a>', '', '### ' + ('Group C: two extra-state CUDA L2 passes' if english else 'C 组：两项 Extra-state CUDA L2 通过'), '', ('Strict independent numerical equality of original classifier persistence operands. L1 reused; no gradient/training/performance claim. ' if english else '原 classifier 持久化张量双端独立捕获并严格逐值相等，复用 L1；无梯度、训练或性能扩展结论。') + '[Evidence / 证据](../support/evidence/' + extra_l2_file + ')', '']
    bf16_file = 'c-switching-l2-bf16-cuda-20261208.en.md' if english else 'c-switching-l2-bf16-cuda-20261208.md'
    lines += ['<a id="c-switching-l2-bf16-cuda-20261208"></a>', '', '### ' + ('Group C: switching CUDA L2 and BF16 L1' if english else 'C 组：切换 CUDA L2 与 BF16 L1'), '', ('Four retained CUDA operand pairs pass independent numerical comparison; the BF16 original passes with actual BF16 CUDA logits. Runtime release and BF16 independent L2 remain open. ' if english else '四组已留存 CUDA 操作数独立数值对照通过；BF16 原例以真实 BF16 CUDA logits 通过。运行时发布及BF16独立L2继续开放。') + '[Evidence / 证据](../support/evidence/' + bf16_file + ')', '']
    merged_l2_file = 'c-merged-adapter-l2-cuda-20261209.en.md' if english else 'c-merged-adapter-l2-cuda-20261209.md'
    lines += ['<a id="c-merged-adapter-l2-cuda-20261209"></a>', '', '### ' + ('Group C: MergedLinear and Adapter CUDA L2' if english else 'C 组：MergedLinear与Adapter CUDA L2'), '', ('Two originals with shared native initialization pass14 independent CUDA operand pairs;L1 reused without double counting. ' if english else '两项原例共享原生初始化，14组CUDA操作数独立数值对照通过，复用L1不重复计数。') + '[Evidence / 证据](../support/evidence/' + merged_l2_file + ')', '']
    reload_file = 'c-peft-reload-l2-cuda-20261209.en.md' if english else 'c-peft-reload-l2-cuda-20261209.md'
    lines += ['<a id="c-peft-reload-l2-cuda-20261209"></a>', '', '### ' + ('Group C: PEFT LoRA reload CUDA L2' if english else 'C 组：PEFT LoRA reload CUDA L2'), '', ('All144 independent CUDA operand pairs match exactly; original L1 reused. ' if english else '144组CUDA原始操作数独立对拍完全一致，复用既有L1。') + '[Evidence / 证据](../support/evidence/' + reload_file + ')', '']
    part_l2_file = 'c-part-l2-cuda-20261209.en.md' if english else 'c-part-l2-cuda-20261209.md'
    lines += ['<a id="c-part-l2-cuda-20261209"></a>', '', '### ' + ('Group C: Part CUDA L2' if english else 'C 组：Part CUDA L2'), '', ('All22 independent original CUDA operand pairs pass, including the saved768x768 Part weight and adapter offload/switching logits. ' if english else '22组原始CUDA操作数独立对照通过，覆盖保存的768x768 Part权重及适配器卸载／切换logits。') + '[Evidence / 证据](../support/evidence/' + part_l2_file + ')', '']
    neft_api_file = 'c-neft-l2-api-cuda-20261209.en.md' if english else 'c-neft-l2-api-cuda-20261209.md'
    lines += ['<a id="c-neft-l2-api-cuda-20261209"></a>', '', '### ' + ('Group C: NEFT-LoRA CUDA L2 and negative API scope' if english else 'C 组：NEFT-LoRA CUDA L2 与负向 API 原断言范围'), '', ('All154 independent NEFT-LoRA operand pairs pass; two original API-only GPU scopes are reused with their weak-assertion limitation stated. ' if english else 'NEFT-LoRA的154组原始操作数独立对照通过；复用两项仅含API断言的GPU原例并注明断言局限。') + '[Evidence / 证据](../support/evidence/' + neft_api_file + ')', '']
    multiple_l2_file = 'c-multiple-adapters-l2-cuda-20261209.en.md' if english else 'c-multiple-adapters-l2-cuda-20261209.md'
    lines += ['<a id="c-multiple-adapters-l2-cuda-20261209"></a>', '', '### ' + ('Group C: multiple-adapter CUDA L2' if english else 'C 组：多适配器 CUDA L2'), '', ('All240 independent original adapter-state operand pairs are bitwise equal under genuine native initialization. ' if english else '全部240组原始适配器状态操作数在原生实际初始化控制下独立对照逐字节一致。') + '[Evidence / 证据](../support/evidence/' + multiple_l2_file + ')', '']
    peft_state_link = 'c-peft-state-find-cuda-20261209.en.md' if english else 'c-peft-state-find-cuda-20261209.md'
    lines += ['<a id="c-peft-state-find-cuda-20261209"></a>', '', '### ' + ('Group C: PEFT state CUDA L2 and model lookup' if english else 'C 组：PEFT状态CUDA L2与模型查找'), '', ('All548 original PEFT state operands are bitwise equal; original CUDA model lookup passes with all201 parameters,2 buffers and12 query modules on CUDA. Lookup has no numeric L2 requirement. ' if english else '548组原始PEFT状态操作数逐字节一致；模型查找原例的201个参数、2个buffer和12个query模块均在CUDA。查找协议不计数值L2。') + '[Evidence / 证据](../support/evidence/' + peft_state_link + ')', '']
    plain_neft_file = 'c-neft-plain-l2-cuda-20261209.en.md' if english else 'c-neft-plain-l2-cuda-20261209.md'
    lines += ['<a id="c-neft-plain-l2-cuda-20261209"></a>', '', '### ' + ('Group C: ordinary NEFT CUDA L2' if english else 'C 组：普通NEFT CUDA L2'), '', ('All800 original NEFT operands pass independent comparison under genuine native noise replay. ' if english else '原生实际噪声重放下，800组原始NEFT操作数独立对照全部通过。') + '[Evidence / 证据](../support/evidence/' + plain_neft_file + ')', '']
    ada_dtype_dora_file = 'c-peft-ada-dtype-dora-cuda-20261209.en.md' if english else 'c-peft-ada-dtype-dora-cuda-20261209.md'
    lines += ['<a id="c-peft-ada-dtype-dora-cuda-20261209"></a>', '', '### ' + ('Group C: AdaLoRA, dtype and DoRA CUDA L2' if english else 'C 组：AdaLoRA、dtype与DoRA CUDA L2'), '', ('All2104 original complete operands pass independent comparison; DoRA derived magnitudes are never replayed. ' if english else '2104组原始完整操作数独立对照全部通过；DoRA派生magnitude不重放。') + '[Evidence / 证据](../support/evidence/' + ada_dtype_dora_file + ')', '']
    ledger_file = 'unit-acceptance-ledger-20261209.en.md' if english else 'unit-acceptance-ledger-20261209.md'
    lines += [
        '<a id="abc-unit-acceptance-20261209"></a>', '',
        '### ' + ('Groups A/B/C official unit acceptance' if english else 'A/B/C 组官方单测验收'), '',
        ('The ledger includes existing A and C evidence and three newly registered B CUDA L1 originals. '
         if english else '台账收录 A、C 组既有证据，并补登记 B 组三项 CUDA L1 原例。')
        + ('[Acceptance ledger]' if english else '[验收台账]') + '(../support/' + ledger_file + '#abc-unit-acceptance)', '',
    ]
    lines += [
        '<a id="efg-unit-acceptance-20261209"></a>', '',
        '### ' + ('Groups E/F/G official unit acceptance' if english else 'E/F/G 组官方单测验收'), '',
        ('The ledger records 11 official nodes. This update adds the two verified Jittor CUDA originals, Janus and LLaVA-OneVision, to CUDA L1. '
         if english else '台账记录 11 个官方节点。本次将两项已核实的 Jittor CUDA 原例 Janus 和 LLaVA-OneVision 纳入 CUDA L1。')
        + ('[Acceptance ledger]' if english else '[验收台账]') + '(../support/' + ledger_file + ')', '',
        ('G also has five reviewed CPU-only Agent template originals (5/5, zero GPU), with preserved assertions and no CUDA L1 credit. ' if english else 'G 组五项 Agent 模板 CPU-only 原例已逐份复核 JUnit 与退出码，5/5 通过、用卡 0，不计 CUDA L1。')
        + ('[CPU evidence (Chinese)]' if english else '[CPU 验收证据]') + '(../support/evidence/g-cpu-agent-five-20261214.md)', '',
    ]
    precision_file = 'c-approved-precision-l2-cuda-20261209.en.md' if english else 'c-approved-precision-l2-cuda-20261209.md'
    lines += ['<a id="c-approved-precision-l2-cuda-20261209"></a>', '', '### ' + ('Group C: FP32 injection and ViT CUDA L2' if english else 'C 组：FP32 注入与 ViT CUDA L2'), '', ('All150 independent original operands pass under the reviewed FP32 precision contract; The prior BF16 failure is retained; subsequent bounded acceptance is recorded below. ' if english else '统一FP32精度协议下，150组原始操作数独立对照全部通过；此前BF16保存重载失败保留；后续限定验收见下文。') + '[Evidence / 证据](../support/evidence/' + precision_file + ')', '']
    bf16_file = 'c-bf16-injection-l2-cuda-20261209.en.md' if english else 'c-bf16-injection-l2-cuda-20261209.md'
    lines += ['<a id="c-bf16-injection-l2-cuda-20261209"></a>', '', '### ' + ('Group C: BF16 injection CUDA L1/L2' if english else 'C 组：BF16 注入 CUDA L1/L2'), '', ('Unchanged original assertions and all146 independent operand pairs pass on the bounded public source. C now has33 accepted GPU nodes,63 host nodes and5 official skips. ' if english else '限定公开源码上，官方原断言及146组独立操作数全部通过。C组GPU33项、主机63项，5项官方跳过。') + '[Evidence / 证据](../support/evidence/' + bf16_file + ')', '']
    sync_file = 'seven-group-unit-sync-20261209.en.md' if english else 'seven-group-unit-sync-20261209.md'
    sync_label = 'Latest seven-group verification records' if english else '七组最新验证记录'
    lines += [f'[{sync_label}](../support/evidence/{sync_file})', '']
    d_scope_file = 'd-maxmemory-original-cuda-20261209.en.md' if english else 'd-maxmemory-original-cuda-20261209.md'
    lines += [('D original-scope GPU acceptance is limited to thirteen unchanged-workload original configurations; bounded8192-block Reward quality is separate; the historical balanced D scope in this evidence contains 23 IDs. ' if english else 'D 组原例GPU验收仅覆盖十三个未缩减原工作量的配置；Reward的8,192块质量单列；该证据对应历史 D 组 23 个责任标识。') + '[' + ('Scope and evidence' if english else '范围与证据') + '](../support/evidence/' + d_scope_file + ')', '']
    lines+=['', '| '+('Configuration / device | Selection and reproducibility | State / limitation' if english else '配置 / 设备 | 选择依据与复现命令 | 状态 / 限制')+' |','|---|---|---|']
    lines.append('| '+('Selected official host nodes / CPU' if english else '选定官方主机节点 / CPU')+' | '+('Original tool and CLI for each batch in the [execution summaries](#execution-results); unpublished wrappers and missing original commands are marked. See [testing notes](testing.en.md).' if english else '各批原工具与 CLI 见[执行摘要](#execution-results)；未发布包装器及无法还原的原命令已标记。见[测试说明](testing.md)。')+' | '+LABELS['partial'][int(english)]+'; '+('raw logs retained privately' if english else '原始日志仓外留存')+' |')
    lines.append('| '+('Selected official nodes / NVIDIA CUDA' if english else '选定官方节点 / NVIDIA CUDA')+' | '+('Original tool/CLI and independent reference in the [execution summaries](#execution-results); see [testing notes](testing.en.md).' if english else '原工具、CLI 与独立参考见[执行摘要](#execution-results)；参见[测试说明](testing.md)。')+' | L1 '+str(total['L1'])+', L2 '+str(total['L2'])+', L3 '+str(total['L3'])+', L4 '+str(total['L4'])+'; '+('levels overlap; full row open' if english else '等级有交集；整行仍未验收')+' |')
    lines+=['',('Parameterized cases count by deduplicated collected node. Levels overlap; L4 counts companion performance comparisons. These bounded historical results do not certify current default pins.' if english else '参数化用例按去重后的实际收集节点计数；等级有交集，L4 为配套性能对照。历史限定结果不证明当前默认固定版本通过。'),'',
            ('[Upstream source index](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests) (source, not execution evidence) · [Execution summaries](#unit-execution-summaries) · [Testing notes](testing.en.md)' if english else '[上游源码索引](https://github.com/modelscope/ms-swift/tree/ff5128777dd3dc5538f1a95fbcc29442c327d7d2/tests)（源码，非运行证据）· [执行摘要](#unit-execution-summaries) · [测试说明](testing.md)'),'',
            '<a id="unit-execution-summaries"></a>','', '### '+('Execution summaries' if english else '执行摘要'),'']
    for cat in unit['categories']:
        group_links=[]
        if cat['cpu_host']:
            group_links.append(batch_links(batches,unit_scene(cat['id'],'cpu'),'cpu',english))
        if cat['cuda']['L1']:
            group_links.append(batch_links(batches,unit_scene(cat['id'],'cuda'),'cuda',english))
        lines+=['<a id="unit-execution-'+cat['id']+'"></a>','', '#### '+cat['en' if english else 'zh'],'',
                ('Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: ' if english else '上游 Swift 源码：[ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)；官方测试范围：')+'`'+UNIT_SCENES[cat['id']]+'`。' if not english else 'Upstream Swift source: [ff512877](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2); original test scope: `'+UNIT_SCENES[cat['id']]+'`.','',
                ('Selected CPU/host: ' if english else '选定 CPU/主机：')+str(cat['cpu_host'])+('; CUDA L1/L2/L3/L4: ' if english else '；CUDA L1/L2/L3/L4：')+'/'.join(str(cat['cuda'][l]) for l in ('L1','L2','L3','L4'))+('. Original Jittor/native batches: ' if english else '。原始 Jittor/原生批次：')+'; '.join(group_links)+('. Raw logs retained privately; source links alone are not execution evidence.' if english else '。原始日志仓外留存；源码链接单独不构成执行证据。'),'']
        note=notes['languages'][language]['notes'].get(cat['id'])
        if note:
            lines.extend([note,''])
    lines.extend(reviewed_c['languages'][language]['sections_markdown'].rstrip('\n').splitlines())
    lines.append('')
    return lines

def validation(registry,titles,lock,english):
    history = load_history(registry, titles, lock)
    suffix='.en' if english else ''
    lines=['# '+('Validation records' if english else '验证记录'),'','[中文](validation.md) · [English](validation.en.md)','',
           ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('CUDA acceptance v2 is a separate assessment of existing evidence; earlier test outcomes and failures remain in their original records. Acceptance follows each fixed upstream example and explicitly requested configuration; optional extensions do not block completion. No task status is promoted from the policy change alone. See [testing rules](testing.en.md#cuda-acceptance-v2).' if english else 'CUDA 验收 v2 对既有证据另作判定；旧测试结果和失败保留在原记录中。验收按固定上游原例及用户明确要求的配置，额外扩展不阻塞原例结项。仅改变规则不提升任务状态。见[测试规则](testing.md#cuda-acceptance-v2)。'),'',
           '['+('Support matrix' if english else '支持范围')+'](support'+suffix+'.md) · ['+('Testing' if english else '测试说明')+'](testing'+suffix+'.md)','',
           '<a id="unit-tests"></a>','', '## '+('Unit tests' if english else '单测'),'']
    lines+=unit_lines(registry,lock,english)
    lines += history_overview(registry, english)
    details=load_details(set(titles))
    limits = cuda_4090_limits(titles)
    for key,title in titles.items():
        task_details=[row for row in details if row['task']==key]
        lines+=['<a id="'+anchor(key)+'"></a>','','## '+title['en' if english else 'zh'],'',
                '['+('Official example' if english else '官方示例')+']('+task_url(key,lock)+')','',
                ]
        if key in history:
            lines += workflow_lines(history[key], lock, english, anchor(key))
            lines += ['### ' + ('Device validation' if english else '设备验证记录'), '']
        if key in limits:
            lines += cuda_4090_lines(key, limits[key], lock, english)
        lines += [
                '| '+('Device | Selected configuration / source | Result | Evidence | Not covered' if english else '设备 | 选定配置 / 来源 | 结果 | 证据 | 未覆盖范围')+' |','|---|---|---|---|---|']
        for dev in ALL_DEVICES:
            record=registry['tasks'][key]['devices'].get(dev)
            if dev == 'cpu' and key in (MLLM_TASK, PADDLE_OCR_TASK, HUNYUAN_OCR_TASK, ACTIVATION_OFFLOAD_TASK) and record is None:
                continue
            if dev=='cpu' and key in (
                    'examples/train/plugins/loss_scale.sh', 'examples/train/plugins/tuner_phi4_mm.sh'):
                continue
            if not record:
                if key==BERT_TASK and dev=='cpu':
                    selected = ('Official BERT LoRA demo, 1,000 JD examples and two public strings'
                                if english else '官方 BERT LoRA 示例，京东评论 1,000 条及两条公开文本')
                    evidence_page = 'bert-infer-login-cpu' + ('.en.md' if english else '.md')
                    evidence = ('[CPU evidence]' if english else '[CPU 验收证据]') + '(cuda-evidence/' + evidence_page + ')'
                    boundary = ('Linux login node, zero GPUs. Numeric comparison covers two public inputs.'
                                if english else 'Linux 登录节点，零 GPU。数值对照覆盖两条公开输入。')
                    lines.append('| CPU | '+selected+' | '+('Selected CPU case passed' if english else 'CPU 限定用例通过')+' | '+evidence+' | '+boundary+' |')
                    continue
                if key=='examples/export/merge_lora.sh' and dev=='cpu':
                    selected=('Qwen2-0.5B SimPO adapter; original merge export, fresh-process reload and one FP32 inference input' if english else 'Qwen2-0.5B SimPO adapter；原合并导出、独立进程重载和一条 FP32 推理输入')
                    evidence='['+('Bounded CPU merge evidence' if english else 'CPU 合并限定证据')+'](cuda-evidence/merge-lora-simpo-cpu.md)'
                    boundary=('Program GPUs: 0, although the allocation included one. This does not update the separate historical CUDA configuration; the earlier pre-export CUDA failure remains.' if english else '程序实际用卡 0，虽分配含一张 GPU；不升级另一个历史 CUDA 配置，早先 CUDA 导出前失败保留。')
                    lines.append('| CPU | '+selected+' | '+('Bounded CPU case passed' if english else 'CPU 限定用例通过')+' | '+evidence+' | '+boundary+' |')
                    continue
                if key=='examples/custom' and dev=='cpu':
                    selected=('Official dataset.py, model.py and model_hf.py' if english else '官方 dataset.py、model.py 和 model_hf.py')
                    dataset = '['+('CPU dataset evidence' if english else 'CPU 数据集证据')+'](cuda-evidence/custom-dataset-cpu.md)'
                    model_page = 'custom-nemotron-cpu' + ('.en.md' if english else '.md')
                    model = '['+('CPU custom model evidence' if english else 'CPU 自定义模型证据')+'](cuda-evidence/'+model_page+')'
                    evidence = dataset+'<br>'+model
                    boundary=('CPU verification covers three linked entrypoints. Both model entrypoints passed the original Swift/Jinja assertion.' if english else 'CPU 已验证三个入口。两个模型入口均通过原 Swift/Jinja 输出一致断言。')
                    lines.append('| CPU | '+selected+' | '+('Selected original CPU case passed' if english else '原例 CPU 限定通过')+' | '+evidence+' | '+boundary+' |')
                    continue
                if key=='examples/export/ollama.sh' and dev=='cpu':
                    selected=('Original ollama.sh with Qwen/Qwen2.5-1.5B-Instruct, automatic model and template selection' if english else '原始 ollama.sh 使用 Qwen/Qwen2.5-1.5B-Instruct，自动识别模型类型和模板')
                    evidence='['+('Original CPU export evidence' if english else 'CPU 原始导出证据')+'](cuda-evidence/ollama-cpu-modelfile-local.md)'
                    boundary=('The sole linked export entrypoint produced a byte-identical Modelfile against independent native Torch; program GPUs: 0. CUDA is unverified; Ollama create/run and GGUF conversion are separate workflows.' if english else '链接内唯一导出入口与独立原生 Torch 生成逐字节一致的 Modelfile；程序实际用卡 0。CUDA 未验证；Ollama create/run 与 GGUF 转换属于独立流程。')
                    lines.append('| CPU | '+selected+' | '+('Linked export case passed on CPU' if english else '链接内导出 case 在 CPU 通过')+' | '+evidence+' | '+boundary+' |')
                    continue
                lines.append('| '+NAMES[dev]+' | '+('No accepted selected configuration' if english else '尚无已验收选定配置')+' | '+status(None,english)+' | — | '+('No device-wide claim' if english else '不作设备整体通过声明')+' |')
                continue
            if dev=='cuda' and key==BERT_TASK:
                selected=('BERT classification, DAMO_NLP/jd:cls#1000, seed 42 and two public strings. The [88d script]('+BERT_SOURCE+') matches the ff512 script byte for byte. Swift 4.5.2 ran at ff512.' if english else 'BERT 分类，DAMO_NLP/jd:cls#1000、种子 42 和两条公开文本。[88d 脚本]('+BERT_SOURCE+') 与 ff512 逐字节一致，运行时为 ff512 Swift 4.5.2。')
                evidence='['+('BERT r14 fixed-configuration evidence' if english else 'BERT r14 固定配置证据')+']('+BERT_EVIDENCE+')'
                boundary=('L1/L2 for r14 with logits checked on two public inputs. L3 inapplicable. The historical L4 workflow record grants no speed claim.' if english else 'r14 的 L1/L2 通过，logits 对照限两条公开输入。L3 不适用。历史 L4 工作流记录不代表性能达标。')
                lines.append('| '+NAMES[dev]+' | '+selected+' | '+status(record,english)+' | '+evidence+' | '+boundary+' |')
                continue
            configs=record['configurations']
            selections=', '.join(c['model']+((' '+c['precision']) if c.get('precision') else '') for c in configs)
            if not selections:selections='Selected configuration in fixed prior record' if english else '固定旧版记录中的选定配置'
            version=record['source_version']
            if version=='pinned-swift':
                revision='['+('Swift source revision' if english else 'Swift 源码版本')+'](https://github.com/modelscope/ms-swift/commit/ff5128777dd3dc5538f1a95fbcc29442c327d7d2)'
            elif version=='earlier-swift':
                revision='['+('Swift source revision' if english else 'Swift 源码版本')+'](https://github.com/modelscope/ms-swift/commit/88d727951203256baa564c643c651b6f8d90fd7e)'
            else:
                revision=('Source revision in fixed prior record' if english else '源码版本见固定旧版记录')
            selected=selections+'; '+revision
            if dev=='cuda' and key=='examples/train/rlhf/simpo.sh':
                selected+=('; separate selected Qwen2-0.5B FP32 batch on Swift ff512877 and Jittor/compat 507742d' if english else '；另有 Swift ff512877、Jittor/compat 507742d 的 Qwen2-0.5B FP32 选定批次')
            if dev=='cuda' and key=='examples/export/merge_lora.sh' and record['status']=='tested':
                selected=('Fixed merge_lora.sh; local Qwen2-0.5B SimPO checkpoint-4, FP32 eager, actual CUDA export and fresh reload' if english else '固定 merge_lora.sh；本地 Qwen2-0.5B SimPO checkpoint-4、FP32 eager，实际 CUDA 导出与独立重载')
            if dev=='cuda' and key=='examples/deploy/seq_cls' and record['status']=='tested':
                selected=('Local Qwen2 sequence-classification checkpoint, FP32, fixed Swift ff512877; task-local Jittor adapter revision' if english else '本地 Qwen2 序列分类 checkpoint、FP32、固定 Swift ff512877；任务局部 Jittor 适配版本')
            if dev=='cuda' and key=='examples/eval/llm' and record['status']=='tested':
                selected=('Fixed ff512877 vllm.sh and sglang.sh; Qwen2.5-1.5B-Instruct BF16, OpenCompass GSM8K 100; tested adapted Swift runtime and isolated SGLang 0.5.9 patch' if english else '固定 ff512877 的 vllm.sh 与 sglang.sh；Qwen2.5-1.5B-Instruct BF16、OpenCompass GSM8K 100 条；实跑适配 Swift 运行时及隔离 SGLang 0.5.9 补丁')
            if dev=='cuda' and key=='examples/infer/transformers' and record['status'] in ('partial','historical'):
                selected=('Earlier Qwen2.5-1.5B FP32 configuration; separate fixed bert.sh CUDA case with two public inputs' if english else '旧版 Qwen2.5-1.5B FP32 配置；另有固定 bert.sh 的两条公开输入 CUDA 用例')
            if dev=='cuda' and key=='examples/train/rlhf/cpo.sh':
                selected+=('; separate selected Qwen2-0.5B FP32 batch on Swift ff512877 and Jittor/compat 507742d' if english else '；另有 Swift ff512877、Jittor/compat 507742d 的 Qwen2-0.5B FP32 选定批次')
            prior='['+('Earlier selected record' if english else '旧版选定记录')+'](https://github.com/JittorEcosystem/jittor-ms-swift/blob/'+PRIOR_REVISION+'/docs/validation.md#'+anchor(key)+')'
            batch_evidence='<br>'.join('['+('Separate adapted batch' if english else '另行适配批次')+': '+row['id']+'](#adaptation-execution-'+row['id']+')' for row in task_details if row['device']==dev)
            evidence=prior+(('<br>'+batch_evidence) if batch_evidence else ('; '+('batch detail pending' if english else '批次明细待补')))
            boundary=('Prior bounded result only; current default pins, other models, precisions and topology remain unverified.' if english else '仅保留既有限定结果；当前默认固定版本、其他模型、精度与拓扑仍待验证。')
            if dev=='cuda' and record['status']=='tested' and key in (
                    'examples/train/plugins/loss_scale.sh', 'examples/train/plugins/tuner_phi4_mm.sh'):
                report = PUBLISHED_OFFICIAL_CASES[key][0][1]
                evidence = '['+('CUDA acceptance evidence' if english else 'CUDA 验收证据')+'](cuda-evidence/'+report+')'
                boundary = ('The original training recipe, independent PyTorch comparison, and fresh-process resume passed on one RTX 4090 with the task-local source patches.' if english else '单张 RTX 4090 使用任务局部源码补丁，原配方训练、独立 PyTorch 对照和新进程续训均通过。')
            if dev=='cuda' and key=='examples/export/merge_lora.sh' and record['status']=='tested':
                boundary=('The selected fixed-link CUDA case passed. The prior cache-guard failures, distinct CPU pass and earlier historical CUDA configuration remain separate; other adapters, models and performance are unverified.' if english else '固定链接选定 CUDA 用例通过。此前缓存门失败、独立 CPU 通过和旧版 CUDA 历史配置均单列保留；其他 adapter、模型及性能未验证。')
            if dev == 'cuda' and key == ACTIVATION_OFFLOAD_TASK and record['status'] == 'tested':
                selected = ('Dual RTX 4090, original Qwen3-8B, BF16 LoRA, FSDP2, 4096-token limit'
                            if english else '双 RTX 4090，原 Qwen3-8B，BF16 LoRA，FSDP2，最大长度 4096')
                page = 'activation-cpu-offload-qwen3-8b' + ('.en.md' if english else '.md')
                label = 'CUDA validation evidence' if english else 'CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{page})'
            if dev=='cuda' and key=='examples/train/rlhf/simpo.sh':
                boundary=('Historical status refers to earlier selected configurations. The separate current-pin batch covers only local FP32 four-step public-default CPO-SimPO (cpo_alpha=1); the earlier preflight failed. Pure cpo_alpha=0 SimPO and the original 3B/BF16/two-GPU/remote recipe remain unverified.' if english else '历史状态对应旧版选定配置；另行当前固定版本批次仅覆盖本地 FP32 四步、公开默认 cpo_alpha=1 的 CPO-SimPO；先前预检失败仍保留。纯 cpo_alpha=0 SimPO 与原 3B/BF16/双卡/远端配方仍未验证。')
            if dev=='cuda' and key=='examples/deploy/seq_cls' and record['status']=='tested':
                evidence='['+('Current fixed-link evidence' if english else '当前固定链接证据')+'](cuda-evidence/seq-cls-official-qwen2-local.md)<br>'+batch_evidence
                boundary=('Both linked server.sh and client.py entrypoints passed for the same local FP32 checkpoint and fixed messages: L1, independent native Torch LAST-position L2, and workflow L4; inference L3 does not apply. The adapter selects Triton attention and NO_COMPILATION only when defaults are implicit. Earlier unadapted and different-pooling failures remain; other checkpoints, pooling semantics and default integrated runtime are not certified.' if english else '同一本地 FP32 checkpoint 与固定消息下，链接内 server.sh、client.py 两入口均完成 L1、独立原生 Torch LAST 位置 L2 和工作流 L4；推理 L3 不适用。适配层仅在默认选项未显式指定时选择 Triton 注意力及 NO_COMPILATION。旧未适配及不同池化失败保留；其他 checkpoint、池化语义与默认集成运行时未认证。')
            if dev=='cuda' and key=='examples/eval/llm' and record['status']=='tested':
                evidence='['+('Fixed-script CUDA evidence' if english else '固定脚本 CUDA 证据')+'](cuda-evidence/eval-llm-gsm8k100-local.md)'
                boundary=('Both linked scripts completed 100 GSM8K predictions and a readable 59.00 score in their selected CUDA configurations. The vLLM Swift child exited zero, but its enclosing receipt failed while parsing a numeric string; the SGLang result requires the documented isolated 0.5.9 patch and the unpatched failure remains. The tested adapted Swift runtime does not certify the unchanged ff512877 runtime or the repository default stack. Exact-token parity and extra 1,319-sample analysis are outside this fixed example.' if english else '两条固定脚本在各自选定 CUDA 配置下均完成 100 条 GSM8K 预测和可读 59.00 指标。vLLM 的 Swift 子进程退出 0，但外层回执因数字字符串解析而失败；SGLang 结果依赖所述隔离 0.5.9 补丁，未打补丁的失败保留。实跑适配 Swift 运行时不认证未改的 ff512877 运行时或仓库默认集成栈。逐 token 对齐与额外 1319 条分析不属于固定原例。')
            if dev=='cuda' and key=='examples/train/rlhf/cpo.sh':
                boundary=('Historical status refers to the earlier selected configuration. The separate current-pin batch covers only local FP32 four-step CPO; the earlier enclosing step failed at its old oracle. Original 7B/BF16/two-GPU/remote recipe remains unverified.' if english else '历史状态对应旧版选定配置；另行当前固定版本批次仅覆盖本地 FP32 四步 CPO，先前外层 step 曾在旧 oracle 失败。原 7B/BF16/双卡/远端配方仍未验证。')
            if dev == 'cuda' and key == 'examples/train/tuners/unsloth' and record['status'] == 'tested':
                selected = ('Qwen2.5-7B-Instruct BF16 LoRA, 1,000 examples, one RTX 4090' if english
                            else 'Qwen2.5-7B-Instruct BF16 LoRA、1,000 条数据、单张 RTX 4090')
                page = 'unsloth-official-231655' + ('.en.md' if english else '.md')
                evidence = ('[Official Unsloth comparison]' if english else '[官方 Unsloth 对照]') + '(cuda-evidence/' + page + ')'
                boundary = ('The fixed-input first update was compared with PyTorch. Full training finished 63 updates with nonzero LoRA weight changes and zero backend fallback.' if english
                            else '首步使用固定输入对照 PyTorch。完整训练完成 63 步，LoRA 权重有非零更新，后端回退为 0。')
            if dev == 'cuda' and key == 'examples/sampler/sample' and record['status'] == 'tested':
                selected = ('Qwen2.5-VL-3B-Instruct, original Math ORM and Qwen2.5-Math-PRM-7B, four RTX 4090 GPUs' if english
                            else 'Qwen2.5-VL-3B-Instruct、原 Math ORM 与 Qwen2.5-Math-PRM-7B、四张 RTX 4090')
                page = 'sampler-sample-official-231143' + ('.en.md' if english else '.md')
                evidence = ('[Official sampling comparison]' if english else '[官方采样对照]') + '(cuda-evidence/' + page + ')'
                boundary = ('PyTorch and Jittor completed the official sampling workflow. Jittor verified all 64 candidates and both reward stages. Numerical parity was not assessed.' if english
                            else 'PyTorch 与 Jittor 均完成官方采样流程。Jittor 验证了 64 个候选和两种评分，数值等价性未评估。')
            if dev=='cuda' and key in ('examples/deploy/seq_cls','examples/sampler/sample') and record['status']=='partial':
                report='seq-cls-http-qwen2-local.md' if key=='examples/deploy/seq_cls' else 'sampler-sample-qwen2-local.md'
                selected=(('Local Qwen2 FP32, public example source 88d72795 and tested Swift 4.6.0.dev0' if english else '本地 Qwen2 FP32，公开示例源码 88d72795、实跑 Swift 4.6.0.dev0') if key=='examples/deploy/seq_cls' else ('Local Qwen2-0.5B FP32, selected source ff512877 and tested Swift 4.5.2' if english else '本地 Qwen2-0.5B FP32，选定源码 ff512877、实跑 Swift 4.5.2'))
                evidence='['+('Bounded local evidence' if english else '本地限定证据')+'](cuda-evidence/'+report+')'
                boundary=(('Only L1/L4 are bounded; same-runtime direct comparison is not independent PyTorch L2. Current pins and other models remain unverified.' if english else '仅 L1/L4 限定通过；同运行时直接推理对照不是独立 PyTorch L2。当前固定版本与其他模型未验证。') if key=='examples/deploy/seq_cls' else ('Only L1 is bounded; independent L2 and original public CLI L4 are not established. Original four-rank recipe remains unverified.' if english else '仅 L1 限定通过；独立 L2 和原公开 CLI L4 未建立。原四卡配方未验证。'))
            if dev=='cuda' and key=='examples/deploy/bert' and record['status']=='tested':
                selected=('Local BERT classifier and adapter, BF16; tested Swift 4.5.2 with task-local Jittor/compat 2.0.2' if english else '本地 BERT 分类模型与 adapter，BF16；实跑 Swift 4.5.2、任务局部 Jittor/compat 2.0.2')
                evidence='['+('Bounded local evidence' if english else '本地限定证据')+'](cuda-evidence/bert-deploy-local.md)'
                boundary=('The fixed linked server.sh and client.py workflow is complete for this one tested CUDA configuration: L1/L4 service and client, plus independent same-asset CUDA L2 logits; L3 does not apply. The task-local runtime does not certify the repository default Jittor/compat pins. Other assets, inputs and earlier failures remain outside this result.' if english else '固定链接的 server.sh 与 client.py 流程在这一组已测 CUDA 配置下完成：服务与客户端 L1/L4，加同资产独立 CUDA logits L2；L3 不适用。任务局部运行时不代表仓库默认 Jittor/compat 固定版本通过；其他资产、输入及早期失败仍留在范围外。')
            if dev == 'cuda' and key == THINK_MODEL_TASK and record['status'] == 'tested':
                selected = ('Single RTX 4090, original Qwen3-8B and DeepSeek-R1-0528-Qwen3-8B, BF16 LoRA, 2048 tokens' if english else '单张 RTX 4090，原 Qwen3-8B 和 DeepSeek-R1-0528-Qwen3-8B，BF16 LoRA，2048 token')
                evidence = '[' + ('CUDA training evidence' if english else 'CUDA 训练证据') + '](cuda-evidence/think-model-cuda.md)'
                boundary = ('All three scripts completed three updates, evaluation and adapter saving against PyTorch. Full-epoch training and resume are outside this evidence.' if english else '三个脚本均完成三次更新、评估与 adapter 保存，且有 PyTorch 对照。证据范围限于三步验收。')
            if dev == 'cuda' and key == QWEN3_VL_TASK and record['status'] == 'partial':
                selected = ('Qwen3-VL-4B mixed on two RTX 4090 GPUs and Qwen3-VL-30B-A3B ZeRO-3 on four, BF16 LoRA, zero candidate DataLoader workers' if english
                            else '双 RTX 4090 的 Qwen3-VL-4B mixed 与四 RTX 4090 的 Qwen3-VL-30B-A3B ZeRO-3，BF16 LoRA，候选侧 0 个 DataLoader worker')
                report = QWEN3_VL_EVIDENCE if english else QWEN3_VL_EVIDENCE.replace('.md', '.zh.md')
                caption = 'CUDA receipts' if english else 'CUDA 验收回执'
                reproduction = 'Reproduction' if english else '复现入口'
                evidence = f'[{caption}](cuda-evidence/{report}) · [{reproduction}](../tools/task_qwen3_vl_cuda/run.sh)'
                boundary = ('273 and 625 updates completed with independent PyTorch comparisons and checkpoint saving. Mixed retained packing and disabled asynchronous execution. ZeRO-3 used CPU parameter-shard offload. The other three scripts, resume and performance remain unverified.' if english
                            else '分别完成 273 与 625 步、独立 PyTorch 对照及检查点保存。mixed 保留 packing 并关闭异步执行。ZeRO-3 将参数分片存放在主机内存。其余三个脚本、训练恢复及性能待验。')
            if dev == 'cuda' and key == VLLM_INFER_TASK and record['status'] == 'partial':
                selected = ('Qwen2.5-VL-3B TP=2, Qwen2.5-7B DP=2 × TP=2, Qwen2.5-Omni-7B DP=2' if english else 'Qwen2.5-VL-3B 双卡 TP、Qwen2.5-7B 四卡 DP×TP、Qwen2.5-Omni-7B 双卡 DP')
                evidence = '[' + ('CUDA evidence' if english else 'CUDA 验收证据') + '](cuda-evidence/official-vllm-cuda.md)'
                boundary = ('Four matched requests per script. Full dataset and MTP remain unverified.' if english else '每个脚本对照四条请求。全量数据和 MTP 待验。')
            if dev == 'cuda' and key == AGENT_TRAIN_TASK and record['status'] == 'partial':
                selected = ('Qwen2.5-3B Hermes LoRA on one GPU and DeepSeek-R1-Distill-Qwen-1.5B ReAct ZeRO-2 on four GPUs, BF16, three updates each' if english else '单卡 Qwen2.5-3B Hermes LoRA 与四卡 DeepSeek-R1-Distill-Qwen-1.5B ReAct ZeRO-2，BF16，各三个优化步') + '; ' + revision
                evidence = '[' + ('Hermes LoRA CUDA evidence' if english else 'Hermes LoRA 单卡证据') + '](cuda-evidence/agent-hermes-lora-cuda.md)'
                evidence += '<br>[' + ('Four-GPU ReAct validation' if english else 'ReAct 四卡验收') + '](cuda-evidence/agent-react-four-cuda.md)'
                evidence += '<br>[' + ('ReAct GPU memory diagnostics' if english else 'ReAct 显存诊断') + '](cuda-evidence/agent-react-cuda-diagnostic.md)'
                boundary = ('Hermes training and both LoRA inference modes passed. Four-GPU ReAct completed three updates, evaluation and saving with zero backend fallbacks. Qwen2.5 full and GLM-4 remain pending hardware. Full training, resume and matched per-batch trajectories are unverified.' if english else 'Hermes 训练与两种 LoRA 推理通过。四卡 ReAct 完成三步、评估和保存，后端 fallback 为零。Qwen2.5 全参及 GLM-4 待硬件，完整训练、续训及逐批配对轨迹待验。')
            if dev=='cuda' and key=='examples/export/quantize' and record['status']=='partial':
                selected = ('BNB NF4, GPTQ, FP8 and AWQ; see script-specific configurations below; ' if english
                            else 'BNB NF4、GPTQ、FP8 和 AWQ；各脚本配置见下表；') + revision
                evidence = '[' + ('Published entrypoint evidence' if english else '已公开入口证据') + '](#quantization-entrypoint-evidence)'
                verified, total, pending = quantization_coverage()
                pending_scripts = ', '.join(f'`{path}`' for path in pending)
                boundary = (f'Published CUDA results cover {verified}/{total} pinned scripts in the recorded configurations. Missing accepted CUDA evidence: {pending_scripts}.'
                            if english else f'已公开的 CUDA 结果按各自配置覆盖固定目录 {verified}/{total} 个脚本。缺少 CUDA 通过证据：{pending_scripts}。')
            if dev == 'cuda' and key == AGENT_DEPLOY_TASK and record['status'] == 'tested':
                selected = ('Qwen2.5-7B-Instruct BF16, vLLM, Hermes, 8192-token context, one RTX 4090' if english
                            else 'Qwen2.5-7B-Instruct BF16、vLLM、Hermes、8192 token 上下文、单张 RTX 4090')
                caption = 'CUDA receipt' if english else 'CUDA 验收回执'
                reproduction = 'Reproduction' if english else '复现入口'
                evidence = f'[{caption}](cuda-evidence/{AGENT_DEPLOY_EVIDENCE}) · [{reproduction}](../tools/task_agent_deploy_cuda/run.sh)'
                boundary = ('Both HTTP response modes completed two-request tool round trips against independent native PyTorch. The Jittor CUDA worker recorded zero fallbacks on all four requests.' if english
                            else '非流式和流式均完成两轮 HTTP 工具调用并通过独立原生 PyTorch 对照。Jittor CUDA worker 四次请求回退均为零。')
            if dev=='cuda' and key=='examples/deploy/lora' and record['status']=='tested':
                selected=('Qwen2.5-7B-Instruct BF16, two official LoRA adapters, vLLM, one RTX 4090' if english else 'Qwen2.5-7B-Instruct BF16、两个官方 LoRA 适配器、vLLM、单张 RTX 4090')
                evidence=('['+('Official three-route CUDA evidence' if english else '官方三路 CUDA 证据')+'](cuda-evidence/lora-deploy-201829.md)<br>['+('Earlier Transformers evidence' if english else '早期 Transformers 证据')+'](cuda-evidence/lora-service-local.md)')
                boundary=('The official server and client passed all three routes against a native PyTorch baseline at a 32,768-token context limit. Verification covers model routing and generated responses with a task-local runtime patch.' if english else '在 32768 token 上下文配置下，官方服务端和客户端的三条路由通过独立 PyTorch 对照。记录覆盖模型路由、生成响应及任务局部运行时补丁。')
            if dev=='cuda' and key in ('examples/deploy/lora','examples/deploy/embedding') and record['status']=='partial':
                report='lora-service-local.md' if key=='examples/deploy/lora' else 'embedding-service-local.md'
                link='['+('Bounded local evidence' if english else '本地限定证据')+'](cuda-evidence/'+report+')'
                evidence=(prior+'<br>' if key=='examples/deploy/lora' else '')+link
                if key=='examples/deploy/lora':
                    boundary=('L1/L4 and L2 have different effective runtimes; earlier failures and the original recipe remain open.' if english else 'L1/L4 与 L2 的有效运行时不同；早期失败和原配方仍未闭环。')
                else:
                    selected = ('Local Qwen2-0.5B, one RTX 4090, 24 ordered HTTP embedding requests; ' if english
                                else '本地 Qwen2-0.5B、单张 RTX 4090、24 条按序 HTTP 嵌入请求；') + revision
                    boundary = ('One local configuration passed against independent CPU PyTorch with zero fallback. Both fixed Qwen3-Embedding-0.6B entrypoints below remain unverified.' if english
                                else '1 组本地配置通过独立 CPU PyTorch 对照，fallback 为 0。下列两个采用 Qwen3-Embedding-0.6B 的固定入口尚无通过证据。')
            if dev=='cuda' and key==EMBEDDING_SERVICE_TASK and record['status']=='tested':
                selected=('Qwen3-Embedding-0.6B BF16, one RTX 4090, SGLang and vLLM eager' if english else 'Qwen3-Embedding-0.6B BF16、单张 RTX 4090、SGLang 与 vLLM eager')
                evidence=('[Official CUDA embedding evidence](cuda-evidence/qwen3-embedding-service-214851-214945.md)<br>[Earlier local evidence](cuda-evidence/embedding-service-local.md)' if english else '[官方嵌入 CUDA 证据](cuda-evidence/qwen3-embedding-service-214851-214945.md)<br>[早期本地证据](cuda-evidence/embedding-service-local.md)')
                boundary=('Official server and client passed with the recorded adapters and a normalized-vector CPU PyTorch reference. SGLang list requests dispatch in order, and vLLM returns raw pooled vectors.' if english else '官方服务端和客户端通过实测适配及原生 CPU PyTorch 归一化向量对照。SGLang 列表按序处理，vLLM 返回原始池化向量。')
            if dev=='cuda' and key=='examples/infer/demo_grounding.py' and record['status']=='tested':
                selected=('Original Qwen2.5-VL-7B-Instruct, swift/test_grounding adapter, BF16, animal.png; '+revision if english else '原始 Qwen2.5-VL-7B-Instruct、swift/test_grounding adapter、BF16、animal.png；'+revision)
                evidence='['+('Official single-image evidence' if english else '官方单图证据')+'](cuda-evidence/grounding-animal-qwen25-vl-local.md)'
                boundary=('The fixed linked animal.png example ran successfully for this task-local CUDA configuration: L1, geometric L2 and workflow L4; L3 is not applicable. The Swift loader and Jittor fixes are delivered to their personal source branches. The exact-output failure and the cancelled optional extension remain preserved. The task-local Swift loader and Jittor fixes are not repository default pins; no other image, model or public performance claim.' if english else '固定链接的 animal.png 原例在这一组任务局部 CUDA 配置下实跑通过：L1、几何 L2 及工作流 L4；L3 不适用。Swift loader 与 Jittor 修复均已交付各自个人源码分支。旧逐位输出失败与已停止的可选扩展保留。任务局部 Swift loader 与 Jittor 修复不代表仓库默认固定版本；不外推其他图片、模型或公开性能。')
            if dev=='cuda' and key=='examples/infer/demo_reranker.py' and record['status']=='tested':
                selected=('Original Qwen3 text FP16 and Qwen3-VL visual BF16 models; '+revision if english else '原始 Qwen3 文本 FP16 与 Qwen3-VL 视觉 BF16 模型；'+revision)
                evidence='['+('Bounded original text evidence' if english else '原始文本限定证据')+'](cuda-evidence/reranker-infer-qwen3-text-local.md)<br>['+('Bounded original visual evidence' if english else '原始视觉限定证据')+'](cuda-evidence/reranker-infer-qwen3-vl-local.md)'
            if dev == 'cuda' and key == 'examples/app' and record['status'] == 'tested':
                selected = ('Five pinned Swift app scripts on one RTX 4090 per run with vLLM or SGLang' if english
                            else '五个固定版 Swift 应用脚本，各自在单张 RTX 4090 上使用 vLLM 或 SGLang')
                page = 'app-qwen2-loopback-local' + ('.en.md' if english else '.md')
                evidence = ('[CUDA app comparison]' if english else '[CUDA 应用对照]') + '(cuda-evidence/' + page + ')'
                boundary = ('Each entrypoint completed one Gradio interaction with the same reply in PyTorch and Jittor. The multimodal case used one image. The evidence covers the recorded runtime settings and payloads.' if english
                            else '五个入口各完成一次 Gradio 交互，PyTorch 与 Jittor 回复一致。图文入口使用一张图片。验证范围为记录中的运行时设置和输入。')
            if dev == 'cuda' and key == MLLM_TASK and record['status'] == 'tested':
                selected = ('Qwen2.5-Omni-7B BF16, two RTX 4090 GPUs, Transformers FlashAttention 2, default audio batch and both streaming formats' if english
                            else 'Qwen2.5-Omni-7B BF16、两张 RTX 4090、Transformers FlashAttention 2、默认音频批量及两种流式写法')
                evidence = ('[Dual-GPU receipt 208861.0](cuda-evidence/{}.json) · [Reproduction](../tools/task_demo_mllm_dual_cuda/run.sh)' if english
                            else '[双卡回执 208861.0](cuda-evidence/{}.json) · [复现入口](../tools/task_demo_mllm_dual_cuda/run.sh)').format(MLLM_EVIDENCE)
                boundary = ('The 1,000 ordered requests and both streaming forms passed against independent PyTorch. Both GPUs executed model layers in every phase. Coverage is limited to the recorded task-local runtime and audio input path.' if english
                            else '1,000 条有序请求及两种流式写法均通过独立 PyTorch 对照，各阶段均有两张卡实际执行模型层。验证范围限于记录的任务局部运行时和音频输入路径。')
            if dev=='cuda' and key=='examples/infer/demo_vllm_reasoning_parser.py' and record['status']=='tested':
                selected=('Qwen3-8B BF16, single RTX 4090, vLLM PIECEWISE, original non-streaming and streaming prompts' if english else 'Qwen3-8B BF16、单张 RTX 4090、vLLM PIECEWISE、原始非流式与流式提示')
                evidence=('[GPU receipt 201895.0](cuda-evidence/qwen3-reasoning-parser-201895.json) · [Reproduction](../tools/task_qwen3_reasoning_parser/run.sh)'
                          if english else '[单卡回执 201895.0](cuda-evidence/qwen3-reasoning-parser-201895.json) · [复现入口](../tools/task_qwen3_reasoning_parser/run.sh)')
                boundary=('Both original requests passed against an independent native vLLM run. The Jittor task-local adapter recorded zero backend fallbacks and 8,598 CUDA Graph replays with the delivered run.sh. Default installation and performance are outside this result.' if english else '两条原始请求通过独立原生 vLLM 对照。任务局部 Jittor adapter 实测后端回退为零，交付入口 run.sh 的 CUDA Graph 重放 8,598 次。默认安装及性能未覆盖。')
            if dev=='cuda' and key=='examples/infer/sglang' and record['status']=='tested':
                selected=('Original Qwen2.5-1.5B-Instruct single-GPU demo and Qwen3-8B two-GPU TP, BF16' if english else '原始 Qwen2.5-1.5B-Instruct 单卡 demo 与 Qwen3-8B 双卡 TP，BF16')
                evidence='['+('Jittor CUDA demo evidence' if english else 'Jittor CUDA demo 证据')+'](cuda-evidence/sglang-demo-201406.md)<br>[TP](cuda-evidence/sglang-tp-201477.md)'
                boundary=('The adapted demo returned streamed text. The adapted two-GPU TP returned 2000 nonempty responses on the same ordered inputs as the native control. The evidence records both runtime configurations.' if english else '适配后的单卡 demo 返回流式回复。双卡 TP 生成 2000 条非空回复，输入顺序与原生对照一致。证据页记录两组实跑配置。')
            if dev=='cuda' and key=='examples/train/multimodal/rlhf/dpo' and record['status']=='partial':
                selected=('Qwen2.5-VL-7B-Instruct BF16 LoRA, two RTX 4090 GPUs, ZeRO-2, RLAIF-V' if english else 'Qwen2.5-VL-7B-Instruct BF16 LoRA、双张 RTX 4090、ZeRO-2、RLAIF-V')
                evidence='['+('Official LoRA training evidence' if english else '官方 LoRA 训练证据')+'](cuda-evidence/multimodal-dpo-lora-205724-208492.md)'
                boundary=('Official lora.sh completed 1,238 updates and final evaluation with a verified two-rank checkpoint and resume. The official four-GPU full.sh awaits validation.' if english else '官方 lora.sh 完成 1,238 步、最终评估和双卡续训与检查点验收。官方四卡 full.sh 待验证。')
            if dev == 'cuda' and key == REFT_TASK and record['status'] == 'tested':
                selected=('Qwen2.5-7B-Instruct BF16, one RTX 4090, 28 rank-4 LoReFT interventions, eager attention' if english else 'Qwen2.5-7B-Instruct BF16、单张 RTX 4090、28 层 rank-4 LoReFT 干预、eager attention')
                full = 'Full-epoch receipt' if english else '完整轮次回执'
                resumed = 'Resume receipt' if english else '续训回执'
                reproduce = 'Reproduction' if english else '复现入口'
                evidence = (f'[{full}](cuda-evidence/reft-201194.md) · [{resumed}](cuda-evidence/reft-resume-214806.md)'
                            f' · [{reproduce}](../tools/task_reft_cuda/run.sh)')
                boundary = ('63 updates, fresh adapter reload and exact step-1 state restoration passed on the patched stack. Resumed loss met the PyTorch tolerance. The stricter same-backend diagnostic and unpatched default stack remain open.' if english
                            else '补丁栈通过 63 次更新、独立 adapter 重载及第 1 步状态精确恢复。续训 loss 通过 PyTorch 对照阈值。同后端严格诊断和未打补丁的默认栈仍待解决。')
            if dev=='cuda' and key=='examples/train/multimodal/audio.sh' and record['status']=='tested':
                selected=('Qwen2-Audio-7B-Instruct BF16 LoRA, one RTX 4090, AISHELL-1 validation' if english else 'Qwen2-Audio-7B-Instruct BF16 LoRA、单张 RTX 4090、AISHELL-1 validation')
                evidence='['+('Single-GPU training evidence' if english else '单卡训练证据')+'](cuda-evidence/aishell-audio-sft-200465-200735.md)'
                boundary=('All 1,241 steps, final evaluation of 143 rows and full checkpoint verified. Independent parameter-level parity is unmeasured.' if english else '验收 1,241 步训练、143 条最终评估样本与完整检查点。独立参数级数值对照未测。')
            if dev=='cuda' and key=='examples/train/multimodal/caption.sh' and record['status']=='tested':
                selected=('Qwen2.5-VL-7B-Instruct BF16 LoRA, one RTX 4090, COCO 2014 captions' if english else 'Qwen2.5-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、COCO 2014 图像描述')
                evidence='['+('Single-GPU training evidence' if english else '单卡训练证据')+'](cuda-evidence/coco-caption-sft-200507-200716.md)'
                boundary=('All 1,245 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured.' if english else '验收 1,245 步训练、最终评估与完整检查点。独立参数级数值对照未测。')
            if dev=='cuda' and key=='examples/train/multimodal/grounding.sh' and record['status']=='tested':
                selected=('Qwen2-VL-7B-Instruct BF16 LoRA, one RTX 4090, COCO visual grounding' if english else 'Qwen2-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、COCO 视觉定位')
                evidence='['+('Single-GPU training evidence' if english else '单卡训练证据')+'](cuda-evidence/coco-grounding-sft-201264-201650.md)'
                boundary=('All 1,238 steps, final evaluation of 200 rows and full checkpoint verified. Independent parameter-level parity is unmeasured.' if english else '验收 1,238 步训练、200 条最终评估样本与完整检查点。独立参数级数值对照未测。')
            if dev=='cuda' and key=='examples/train/multimodal/ocr.sh' and record['status']=='tested':
                selected=('Qwen2.5-VL-7B-Instruct BF16 LoRA, one RTX 4090, handwritten LaTeX OCR' if english else 'Qwen2.5-VL-7B-Instruct BF16 LoRA、单张 RTX 4090、手写 LaTeX OCR')
                evidence='['+('Single-GPU training evidence' if english else '单卡训练证据')+'](cuda-evidence/latex-ocr-sft-200466-200714.md)'
                boundary=('All 1,250 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured.' if english else '验收 1,250 步训练、最终评估与完整检查点。独立参数级数值对照未测。')
            if dev=='cuda' and key=='examples/train/multimodal/video.sh' and record['status']=='tested':
                selected=('Qwen2.5-VL-7B-Instruct BF16 LoRA, two RTX 4090 GPUs, VideoChatGPT, ZeRO-2' if english else 'Qwen2.5-VL-7B-Instruct BF16 LoRA、两张 RTX 4090、VideoChatGPT、ZeRO-2')
                evidence='['+('Dual-GPU training evidence' if english else '双卡训练证据')+'](cuda-evidence/videochatgpt-sft-200387-200715.md)'
                boundary=('All 199 steps, final evaluation and full checkpoint verified. Independent parameter-level parity is unmeasured.' if english else '验收 199 步训练、最终评估与完整检查点。独立参数级数值对照未测。')
            if dev=='cuda' and key=='examples/eval/vlm' and record['status']=='tested':
                selected=('Qwen2.5-VL-3B-Instruct BF16, single RTX 4090, vLLM PIECEWISE, RealWorldQA 100' if english else 'Qwen2.5-VL-3B-Instruct BF16、单张 RTX 4090、vLLM PIECEWISE、RealWorldQA 100 样本')
                evidence='['+('Selected CUDA evaluation evidence' if english else '单卡 CUDA 评估证据')+'](cuda-evidence/realworldqa-vllm-piecewise-200504.md)'
                boundary=('Official prediction and exact-match scoring completed at 68/100. A separate eager baseline reached 67/100. PIECEWISE used 280 Jittor CUDA Graph replays. Independent native parity covers one image.' if english else '官方预测与精确匹配评分完成，答对 68/100。另有 eager 对照记录为 67/100。PIECEWISE 实测 280 次 Jittor CUDA Graph 重放，独立原生对照覆盖一张图。')
            if dev=='cuda' and key==SELF_COGNITION_TASK and record['status']=='tested':
                selected=(selections+'; single RTX 4090; tested Jittor/compat pin `4b92e2e`; '+revision
                          if english else selections+'；单张 RTX 4090；实测 Jittor/compat 固定版本 `4b92e2e`；'+revision)
                label='Default-installation CUDA evidence' if english else '默认安装 CUDA 证据'
                evidence=f'[{label}]({SELF_COGNITION_EVIDENCE})'
                boundary=('All four official entrypoints passed on the default installation at the recorded pins. Both 94-step LoRA runs produced nonzero updates and their checkpoints reloaded for the original inference prompts. Parameter-level L2 and performance remain unmeasured.'
                          if english else '四个官方入口均在登记的默认安装版本下通过。两条 94 步 LoRA 训练均有非零更新，各自的 checkpoint 均可重载完成原始推理。参数级 L2 和性能未测。')
            if dev=='cuda' and key=='examples/eval/eval_url' and record['status']=='tested':
                suffix = '.en.md' if english else '.md'
                selected = ('Qwen2.5-0.5B-Instruct BF16 on one RTX 4090 per workflow, Swift ff512877'
                            if english else 'Qwen2.5-0.5B-Instruct BF16，每个流程均用单张 RTX 4090，Swift ff512877')
                evidence = (('[Full ARC evidence]' if english else '[ARC 全量证据]') +
                            '(cuda-evidence/eval-url-arc-234026' + suffix + ') · ' +
                            ('[GSM8K workflow and L2 evidence]' if english else '[GSM8K 流程与 L2 证据]') +
                            '(cuda-evidence/eval-url-gsm8k-qwen25-l2-local' + suffix + ')')
                boundary = ('Both pinned entrypoints passed. eval.sh scored 42.0% on 100 GSM8K questions. demo.py scored 57.13% on all 3,548 ARC test questions. Independent native PyTorch logits parity covers two GSM8K prompts. Both workflows used task-local CUDA runtimes.'
                            if english else '两个固定入口均通过。eval.sh 完成 GSM8K 100 条，准确率 42.0%。demo.py 完成 ARC 全量 3,548 条，准确率 57.13%。独立原生 PyTorch logits 对照覆盖两条 GSM8K 提示。两个流程均使用任务局部 CUDA 运行时。')
            if dev=='cuda' and key=='examples/sampler/distill' and record['status']=='partial':
                selected=('Local Qwen2 ~0.5B FP32 teacher, eight arithmetic rows, MathORM/client, public Swift sampling API' if english else '本地 Qwen2 约 0.5B FP32 教师、八条算术样本、MathORM/client、公开 Swift 采样 API')
                evidence='['+('Bounded local evidence' if english else '本地限定证据')+'](cuda-evidence/sampler-distill-qwen2-local.md)'
                boundary=('Only adapted single-GPU L1/L4 are bounded; independent L2 is absent and L3 does not apply to read-only sampling. Original Ray/cloud/PRM recipe and current default installed stack remain unverified.' if english else '仅适配后单卡 L1/L4 限定通过；缺独立 L2，只读采样 L3 不适用。原 Ray/云端/PRM 配方和当前默认安装栈未验证。')
            if dev=='cuda' and key=='examples/custom' and record['status']=='partial':
                evidence='['+('Bounded CUDA evidence' if english else 'CUDA 限定证据')+'](cuda-evidence/custom-qwen2-local.md)<br>['+('Original CPU dataset evidence' if english else '原例 CPU 数据集证据')+'](cuda-evidence/custom-dataset-cpu.md)'
                boundary=('A substitute Qwen2 training configuration passed L1–L4. Original CPU results are listed in the CPU row. Later SmolLM2 regressions failed and remain open. No full-row pass.' if english else '替代 Qwen2 训练配置限定 L1–L4 通过；官方入口的 CPU 结果见 CPU 行。后续 SmolLM2 回归失败保留，不作整行通过。')
            if dev == 'cuda' and key == AGENT_INFER_TASK and record['status'] == 'tested':
                selected = ('Qwen2.5-1.5B-Instruct BF16, TransformersEngine, one RTX 4090'
                            if english else 'Qwen2.5-1.5B-Instruct BF16、TransformersEngine、单张 RTX 4090')
                label = 'Agent inference CUDA evidence' if english else 'Agent 推理 CUDA 证据'
                page = AGENT_INFER_EVIDENCE + ('.en.md' if english else '.md')
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('Both default branches passed on the tested Jittor build with zero fallback. '
                            'Independent PyTorch CUDA comparison covered 211 positions with zero argmax mismatches.'
                            if english else '两条默认分支在已测 Jittor 构建上通过，CUDA fallback 为 0。'
                            '独立 PyTorch CUDA 对照覆盖 211 个位置，最高分 token 全部一致。')
            if dev == 'cuda' and key == QWEN3_TTS_TASK and record['status'] == 'tested':
                page = QWEN3_TTS_EVIDENCE + ('.en.md' if english else '.md')
                label = 'Qwen3-TTS CUDA evidence' if english else 'Qwen3-TTS CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('Two RTX 4090s, 103 BF16 full-training updates and synthesis from the final checkpoint. '
                            'Codec parity was tested separately with cuDNN TF32 disabled.'
                            if english else '双 RTX 4090 完成 103 次 BF16 全参更新和最终检查点合成。'
                            '音频 codec 另在关闭 cuDNN TF32 的配置下对照。')
            if dev == 'cuda' and key == MINICPMV_TASK and record['status'] == 'tested':
                page = MINICPMV_EVIDENCE + ('.en.md' if english else '.md')
                label = 'MiniCPM-V CUDA evidence' if english else 'MiniCPM-V CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('One RTX 4090, official BF16 LoRA run with 1,250 updates and 25 evaluations.'
                            if english else '单张 RTX 4090，官方 BF16 LoRA 配置，1,250 次更新和 25 次评估。')
            if dev == 'cuda' and key == OCR_NOTEBOOK_TASK and record['status'] == 'tested':
                suffix = '.en.md' if english else '.md'
                label = 'OCR Notebook CUDA evidence' if english else '文字识别 Notebook CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/ocr-notebook-cuda{suffix})'
                boundary = ('One RTX 4090 for each stage. One training epoch on the original LaTeX OCR split, followed by fresh-process checkpoint reload and all ten Notebook predictions.'
                            if english else '训练和推理分别使用单张 RTX 4090。完成原 LaTeX OCR 划分的一轮训练，独立进程重载最终检查点并完成 Notebook 十条预测。')
            if dev == 'cuda' and key == 'examples/models/internvl3' and record['status'] == 'tested':
                label = 'Training and reload evidence' if english else '训练和重载证据'
                suffix = '.en.md' if english else '.md'
                evidence = f'[{label}](cuda-evidence/internvl3-8b-training{suffix})'
            if dev == 'cuda' and key == GROUNDING_NOTEBOOK_TASK and record['status'] == 'tested':
                suffix = '.en.md' if english else '.md'
                train_label = 'Training and fresh-process reload' if english else '训练与独立重载验收'
                infer_label = 'Original public adapter inference' if english else '原公开 adapter 推理验收'
                evidence = (f'[{train_label}](cuda-evidence/grounding-notebook-training-cuda{suffix}) · '
                            f'[{infer_label}](cuda-evidence/grounding-notebook-cuda{suffix})')
                boundary = ('One RTX 4090 per stage. The original 124-step training completed and the final adapter was reloaded in a fresh process for all 20 validation requests and box rendering. The original public adapter has separate evidence.'
                            if english else '各阶段单张 RTX 4090。原训练完成 124 步，独立进程重载最终 adapter，完成验证集 20 条推理和绘框。原公开 adapter 另有验收证据。')
            if dev == 'cuda' and key == 'examples/models/deepseek_ocr' and record['status'] == 'tested':
                suffix = '.en.md' if english else '.md'
                label = 'DeepSeek-OCR CUDA evidence' if english else 'DeepSeek-OCR CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/deepseek-ocr-official-cuda{suffix})'
                boundary = ('Recorded training and base-model inference configurations. Training completed 1,249 updates and 25 evaluations.'
                            if english else '覆盖记录中的训练及底模推理配置。训练完成 1,249 次更新和 25 次评估。')
            if dev == 'cuda' and key == OVIS2_TASK and record['status'] == 'tested':
                page = OVIS2_EVIDENCE + ('.en.md' if english else '.md')
                label = 'Ovis2 CUDA evidence' if english else 'Ovis2 CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('One RTX 4090, official BF16 LoRA run with 1,250 updates and 25 evaluations.'
                            if english else '单张 RTX 4090，官方 BF16 LoRA 配置，1,250 次更新和 25 次评估。')
            if dev == 'cuda' and key == DEEPSEEK_VL2_TASK and record['status'] == 'tested':
                page = DEEPSEEK_VL2_EVIDENCE + ('.en.md' if english else '.md')
                label = 'DeepSeek-VL2 CUDA evidence' if english else 'DeepSeek-VL2 CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('One RTX 4090, official handwritten LaTeX OCR LoRA configuration. Three-step PyTorch CUDA comparison, complete training and independent reload passed.'
                            if english else '单张 RTX 4090，官方 LaTeX OCR 手写子集 LoRA 配置。三步原生对照、完整训练与独立重载通过。')
            if dev == 'cuda' and key == HUNYUAN_OCR_TASK and record['status'] == 'tested':
                selected = ('HunyuanOCR BF16 LoRA, handwritten LaTeX OCR, one RTX 4090; ' + revision
                            if english else 'HunyuanOCR BF16 LoRA、LaTeX OCR 手写子集、单张 RTX 4090；' + revision)
                page = HUNYUAN_OCR_EVIDENCE + ('.en.md' if english else '.md')
                label = 'Single-GPU training evidence' if english else '单卡训练证据'
                evidence = f'[{label}](cuda-evidence/{page})'
                boundary = ('The official configuration completed 1,250 updates, 25 evaluations, and the final checkpoint with zero fallbacks.'
                            if english else '官方配置完成 1,250 次更新、25 次评估并保存末次 checkpoint，fallback 为 0。')
            if dev == 'cuda' and key == PADDLE_OCR_TASK and record['status'] == 'tested':
                selected = ('PaddleOCR-VL-1.6 BF16 LoRA, handwritten LaTeX OCR, one RTX 4090; ' + revision
                            if english else 'PaddleOCR-VL-1.6 BF16 LoRA、LaTeX OCR 手写子集、单张 RTX 4090；' + revision)
                page = PADDLE_OCR_EVIDENCE + ('.en.md' if english else '.md')
                evidence = ('[Single-GPU training evidence]' if english else '[单卡训练证据]') + f'(cuda-evidence/{page})'
                boundary = ('Official configuration completed 125 updates and three evaluations, with 252 LoRA updates and zero fallbacks.'
                            if english else '官方配置完成 125 次更新及三次评估，252 个 LoRA 参数实际更新，fallback 为 0。')
            if dev=='cuda' and key=='examples/deploy/reranker' and record['status']=='tested':
                selected=('Original BGE FP32 and Qwen3-Reranker-0.6B BF16, Torch/vLLM CUDA, three original entrypoints; '+revision if english else '原 BGE FP32 与 Qwen3-Reranker-0.6B BF16、Torch/vLLM CUDA、三个原入口；'+revision)
                evidence='['+('Original service entrypoint evidence' if english else '原服务入口证据')+'](cuda-evidence/reranker-service-original-local.md)'
                boundary=('All three fixed-link official entrypoints passed in two selected CUDA configurations with independent native score comparisons. The necessary Swift patch was tested locally but its personal remote delivery is unverified; Jittor core and integrated default pins are not certified. Earlier failures remain; public performance was not measured.' if english else '固定链接内三个官方入口在两组已测 CUDA 配置下全部完成功能验收，并有独立原生分数对照。必要 Swift 补丁仅经本地实跑，个人远端交付未核实；不宣称 Jittor core 或集成默认固定版本通过。早期失败保留，公开性能未测。')
            if dev=='cuda' and key=='examples/infer/transformers' and record['status'] in ('partial','historical'):
                boundary=('The fixed bert.sh CUDA functional case passed with labels 1,0. The earlier Qwen2.5 FP32 record remains historical. Five other linked scripts lack current official-entry evidence; numerical L2 and performance are not claimed for bert.sh.' if english else '固定 bert.sh CUDA 功能用例以标签 1、0 通过；旧版 Qwen2.5 FP32 记录仍为历史证据。目录另五个脚本尚缺当前官方入口证据；bert.sh 不宣称数值 L2 或性能通过。')
            if dev == 'cuda' and key == LMDEPLOY_TASK and record['status'] == 'tested':
                label = 'Official LMDeploy CUDA evidence' if english else 'LMDeploy 官方 CUDA 验收'
                page = 'lmdeploy-official-cuda.en.md' if english else LMDEPLOY_EVIDENCE
                evidence = f'[{label}](cuda-evidence/{page})<br>' + batch_evidence
            if dev == 'cuda' and key == EMBEDDING_INFER_TASK and record['status'] == 'tested':
                label = 'Original CUDA embedding evidence' if english else '原版嵌入 CUDA 验收证据'
                evidence = f'[{label}](cuda-evidence/{EMBEDDING_INFER_EVIDENCE})<br>' + batch_evidence
            if dev == 'cuda' and key == EMBEDDING_INFER_TASK and record['status'] == 'partial':
                evidence='['+('Bounded CUDA evidence' if english else 'CUDA 限定证据')+'](cuda-evidence/embedding-infer-qwen2-local.md)'
                boundary=('Only the text function with a substitute Qwen2 checkpoint passed L1/L4. The exact-output comparison reused the same Swift engine, so independent native L2 is pending. L3 does not apply; original Qwen3 and default visual branch are unverified.' if english else '仅替代 Qwen2 权重的文本函数限定 L1/L4 通过；零差对照复用了同一 Swift 引擎，独立原生 L2 待补；L3 不适用，原 Qwen3 与默认视觉分支未验证。')
            if record['status']=='failed':boundary=('Latest adapted regression failed; prior result and failure remain in the fixed record. No pass promoted.' if english else '最新适配回归失败；旧版保留既有结果及失败，不提升通过状态。')
            elif record['status']=='pending':boundary=('Historical reuse needs recheck against this repository.' if english else '历史复用需按本仓重新核验。')
            elif record['status']=='tested' and key=='examples/infer/demo_reranker.py' and dev=='cuda':
                boundary=('The fixed linked example is complete for two tested CUDA configurations: the default visual function and the separately invoked text function. Each has bounded L1/L2/L4 evidence; L3 is not applicable. Task-local math attention implements the flash_attention_2 interface; native fused FA2 is unverified. A separate broader core gate failed on baseline/build prerequisites and is outside this example acceptance; other inputs and earlier failures remain visible.' if english else '固定链接用例完成（两组已测 CUDA 配置）：默认视觉函数及单独调用的文本函数各有 L1/L2/L4 限定证据，推理 L3 不适用。任务局部 math attention 适配 flash_attention_2 接口，原生 fused FA2 未验。独立的更广 core 门因基线或构建前提失败，不属于此用例验收；其他输入未覆盖，早期失败保留。')
            elif record['status'] == 'tested' and key == LMDEPLOY_TASK and dev == 'cuda':
                boundary = ('Both fixed scripts completed 1,000 original inputs in the same order as the native CUDA baselines. The text probe matched independent PyTorch CUDA first tokens. The multimodal candidate runs Jittor CUDA vision encoding in a separate process and uses native TurboMind for TP=2 generation.'
                            if english else '两个固定脚本均完成 1,000 条原始输入，顺序与原生 CUDA 基线一致。文本首 token 与独立 PyTorch CUDA 一致。图文候选由独立 Jittor CUDA 进程编码，原生 TurboMind 执行双卡生成。')
            elif record['status'] == 'tested' and key == EMBEDDING_INFER_TASK and dev == 'cuda':
                boundary = ('Both original branches passed on one RTX 4090 each with FlashAttention 2 and independent CUDA PyTorch vector and score comparisons. The result covers the recorded task-local runtime.'
                            if english else '两个原版分支分别在单张 RTX 4090 上通过 FlashAttention 2 推理及独立 CUDA PyTorch 向量与得分对照，范围为所登记的任务局部运行时。')
            elif record['status']=='tested' and key=='examples/infer/demo_grounding.py' and dev=='cuda':
                pass  # The fixed original image is bounded by its task-local runtime above.
            elif record['status']=='tested' and key=='examples/deploy/seq_cls' and dev=='cuda':
                pass  # The two fixed linked entrypoints are bounded by their local checkpoint above.
            elif record['status']=='tested' and key=='examples/eval/llm' and dev=='cuda':
                pass  # Task-local Swift and patched SGLang identities are stated above.
            elif record['status']=='tested' and key=='examples/deploy/bert' and dev=='cuda':
                pass  # The task-specific boundary above preserves its local runtime.
            elif record['status']=='tested' and key=='examples/deploy/reranker' and dev=='cuda':
                pass  # Three original entrypoints are complete for the selected local runtime.
            elif record['status']=='tested' and key in VERIFIED_OFFICIAL_CUDA_WORKFLOWS and dev=='cuda':
                pass  # Each row already gives the tested source scope and remaining checks.
            elif record['status']=='tested' and key=='examples/infer/sglang' and dev=='cuda':
                pass  # Retain the two task-specific boundaries above.
            elif record['status']=='tested' and key==ACTIVATION_OFFLOAD_TASK and dev=='cuda':
                boundary = ('Two optimizer steps passed with the same batches as native PyTorch, sharded model and optimizer readback, and fresh-process resume. Evidence covers the selected two-step configuration with its task-local runtime.'
                            if english else '同批输入通过两步 PyTorch 对照、模型和优化器分片读回及独立进程续训。证据限于选定的两步配置及其任务局部运行时。')
            elif record['status'] == 'tested' and key == OCR_NOTEBOOK_TASK and dev == 'cuda':
                pass  # The evidence above specifies the covered notebook cells.
            elif record['status'] == 'tested' and key == GROUNDING_NOTEBOOK_TASK and dev == 'cuda':
                pass  # The evidence above specifies the scope of both runs.
            elif record['status']=='tested' and key==SELF_COGNITION_TASK and dev=='cuda':
                pass  # The default-installation evidence is scoped to its exact tested pin.
            elif record['status']=='tested':
                boundary=('A selected configuration passed on the Jittor/compat/Swift source pins recorded in its evidence. This covers only the recorded scope; the full L1–L4 suite and integrated package are not certified.' if english else '选定配置按其证据所登记的 Jittor/compat/Swift 版本通过；仅覆盖登记范围，不表示整套 L1–L4 或集成包全量通过。')
            lines.append('| '+NAMES[dev]+' | '+selected+' | '+status(record,english)+' | '+evidence+' | '+boundary+' |')
        lines.append('')
        diagnostic_section = CUDA_FOLLOW_UP_DIAGNOSTICS.get(key)
        if diagnostic_section:
            label = 'CUDA diagnostic evidence' if english else 'CUDA 诊断证据'
            lines += [f'[{label}](cuda-evidence/cuda-follow-up-diagnostics-20261123.md#{diagnostic_section})', '']
        if key=='examples/infer/demo_grounding.py':
            lines += [(
                'The fixed upstream example uses only `animal.png`. Review the original CUDA output with class and object-count checks, one-to-one box matching, IoU ≥ 0.95 and coordinate error ≤ max(2 pixels, 0.2% of the corresponding side). The roughly 30-image extension is optional material, not a completion requirement. Earlier strict-output failures and extension logs remain preserved. The delivered task-local source and bounded result are recorded below.'
                if english else
                '固定上游示例仅使用 `animal.png` 单图。原例 CUDA 输出按类别、目标数、一对一框匹配、IoU ≥ 0.95 和坐标误差 ≤ max(2 像素，对应边长的 0.2%) 复核。约 30 图扩展仅为可选材料，不是结项条件。旧严格输出失败和扩展日志保留；任务局部源码交付及限定结果见下文。'), '']
        if key == EMBEDDING_SERVICE_TASK:
            lines += ['', ('| Official entrypoint | Default model / backend | NVIDIA CUDA result |' if english
                           else '| 官方入口 | 默认模型 / 后端 | NVIDIA CUDA 结果 |'), '|---|---|---|']
            for script, backend in (('server.sh', 'SGLang'), ('client.py', 'vLLM')):
                url = f"{lock['repository']}/blob/{lock['commit']}/{key}/{script}"
                result = 'Verified' if english else '已验证'
                evidence = 'cuda-evidence/qwen3-embedding-service-214851-214945.md'
                lines.append(f'| [`{script}`]({url}) | Qwen/Qwen3-Embedding-0.6B / {backend} | [{result}]({evidence}) |')
        if key == QUANTIZE_TASK:
            lines += ['', '<a id="quantization-entrypoint-evidence"></a>']
        if key in ADAPTED_CUDA_CASES:
            label = 'Selected CUDA run' if english else '选定 CUDA 运行'
            lines += ['', f'| {label} |', '|---|']
            for en, zh, page in ADAPTED_CUDA_CASES[key]:
                description = en if english else zh
                lines.append(f'| [{description}](cuda-evidence/{page}) |')
        if key in PUBLISHED_OFFICIAL_CASES:
            lines += ['', ('Previously published selected entrypoint evidence (bounded to each linked configuration):' if english else '已公开的选定入口证据（各自仅限链接中的配置）：'), '',
                      '| '+('Official entrypoint | Published result' if english else '官方入口 | 已公开结果')+' |', '|---|---|']
            for item in PUBLISHED_OFFICIAL_CASES[key]:
                script, evidence_page = item[:2]
                if key in (AGENT_INFER_TASK, PADDLE_OCR_TASK, HUNYUAN_OCR_TASK, LMDEPLOY_TASK, DEEPSEEK_VL2_TASK, MINICPMV_TASK, OVIS2_TASK, QWEN3_TTS_TASK, OCR_NOTEBOOK_TASK) and not english:
                    evidence_page = evidence_page.replace('.en.md', '.md')
                if key == QWEN3_VL_TASK and not english:
                    evidence_page = evidence_page.replace('.md', '.zh.md')
                fragment = '#' + anchor(item[2]) if len(item) == 3 else ''
                revision = lock['commit']
                source_url = 'https://github.com/modelscope/ms-swift/blob/'+revision+'/'+script
                evidence_link = evidence_page if evidence_page.startswith('../') else 'cuda-evidence/'+evidence_page
                label = ('Verified' if english else '已验证') if key in (BERT_TASK, AGENT_INFER_TASK, PADDLE_OCR_TASK, HUNYUAN_OCR_TASK, LMDEPLOY_TASK, DEEPSEEK_VL2_TASK, MINICPMV_TASK, OVIS2_TASK, QWEN3_TTS_TASK, OCR_NOTEBOOK_TASK) else (
                    'Bounded result' if english else '限定结果')
                extra = ''
                if script == QUANTIZE_TASK + '/bert/gptq.sh':
                    label = ('Merge, 4-bit export and reload passed with cuDNN SDPA' if english
                             else 'cuDNN SDPA 下合并、4-bit 导出和重载通过')
                    quality = 'Separate unit test · 500 held-out samples' if english else '独立单测 · 500 条留出集'
                    extra = f' · [{quality}](validation-d-export-bert-gptq-original-20261205.md)'
                elif script == QUANTIZE_TASK + '/fp8.sh':
                    label = ('Qwen2.5-3B-Instruct FP8 export passed' if english
                             else 'Qwen2.5-3B-Instruct FP8 导出通过')
                    quality = 'Separate unit test · perplexity on 512 samples' if english else '独立单测 · 512 条困惑度对照'
                    extra = f' · [{quality}](validation-d-export-fp8-native-20261205.md)'
                lines.append(f'| [`{script}`]({source_url}) | [{label}]({evidence_link}{fragment}){extra} |')
            if key == AGENT_INFER_TASK:
                label = 'Verified' if english else '已验证'
                page = AGENT_INFER_EVIDENCE + ('.en.md' if english else '.md')
                lines.append(f'| `infer_stream` (`demo_agent.py`) | [{label}](cuda-evidence/{page}#infer-stream) |')
            if key == 'examples/export/quantize':
                lines += ['', ('BERT GPTQ still shows numerical differences with default FlashAttention. '
                               'The additional broad regression after FP8 export failed. The 12 focused checks passed. '
                               'Independent unit tests add quality evidence without increasing script coverage.'
                               if english else 'BERT GPTQ 默认 FlashAttention 路径仍有数值差异。'
                               'FP8 导出后追加的广泛回归失败，后续 12 项定向回归通过。'
                               '独立单测补充质量证据，不重复计入脚本覆盖数。'), '']
            elif key in (AGENT_DEPLOY_TASK, 'examples/deploy/bert', 'examples/deploy/lora', 'examples/deploy/seq_cls'):
                lines += ['', ('The server and client entrypoints share one tested service configuration; they do not add two configuration passes.' if english else 'server 与 client 入口共享同一组已测服务配置，不累计为两组配置通过。'), '']
        recorded=[(dev,registry['tasks'][key]['devices'].get(dev)) for dev in DEVICES
                  if registry['tasks'][key]['devices'].get(dev) and
                  (registry['tasks'][key]['devices'][dev]['status'] in ('tested','historical','failed') or
                   (key in ('examples/infer/demo_grounding.py','examples/deploy/bert','examples/deploy/lora','examples/deploy/reranker','examples/deploy/seq_cls','examples/sampler/sample','examples/sampler/distill','examples/app','examples/export/quantize','examples/infer/demo_reranker.py','examples/custom','examples/infer/demo_agent.py','examples/infer/demo_embedding.py','examples/infer/transformers','examples/eval/eval_url') and dev=='cuda' and registry['tasks'][key]['devices'][dev]['status']=='partial'))]
        if key=='examples/export/ollama.sh':
            lines += ['', ('The unchanged script produced identical 489-byte Modelfiles with native PyTorch and the patched Jittor runtime. The older 516-byte comparison used a different local path and explicit model and template flags. Both runs cover CPU/meta export only. See the evidence for the exact runtime and file hashes.' if english else '原脚本在原生 PyTorch 与应用修复的 Jittor 环境中生成了逐字节一致的 489 字节 Modelfile。早期 516 字节记录使用不同的本地路径，并显式指定模型类型和模板。两次仅验证 CPU/meta 导出，具体运行环境与文件哈希见证据。'), '']
        if recorded and key not in (BERT_TASK, REFT_TASK, SELF_COGNITION_TASK, OCR_NOTEBOOK_TASK, GROUNDING_NOTEBOOK_TASK, 'examples/models/internvl3'):
            lines += [('Selected configurations:' if english else '已选配置：'), '',
                      '| '+('Configuration | Model / input / precision / version | Reference / tolerance | Scope and limit' if english else '配置 | 模型 / 输入 / 精度 / 版本 | 对照 / 容差 | 范围与限制')+' |',
                      '|---|---|---|---|']
            if task_details:
                for row in task_details:
                    lines.append('| `'+row['id']+'` | '+', '.join(detail_field(row,k,english) for k in ('model','input','precision','version'))+
                                 ' | '+detail_field(row,'reference',english)+' | '+detail_field(row,'levels',english)+'; '+detail_field(row,'limit',english)+' |')
            else:
                for dev,record in recorded:
                    selections=', '.join(c['model']+((' '+c['precision']) if c.get('precision') else '') for c in record['configurations'])
                    scope=('Selected configuration on the recorded source pins only; full L1–L4 and integrated package unverified' if english else '仅所登记源码版本的选定配置；整套 L1–L4 与集成包全量未验收') if record['status']=='tested' else ('Earlier bounded record only; no current-default claim' if english else '仅保留旧版限定记录；不外推当前默认版本')
                    lines.append('| '+NAMES[dev]+' | '+(selections or ('Configuration pending' if english else '配置待补'))+
                                 '; '+('input and tested software identity pending' if english else '输入与实跑软件身份待补')+
                                 ' | '+('Independent reference and tolerance pending' if english else '独立对照及容差待补')+
                                 ' | '+scope+' |')
            lines += ['', '| '+('Configuration | Actual tool / command | Result and evidence' if english else '配置 | 实际工具 / 命令 | 结果与证据')+' |',
                      '|---|---|---|']
            if task_details:
                for row in task_details:
                    lines.append('| `'+row['id']+'` | '+detail_field(row,'tool',english)+
                                 ' | '+detail_field(row,'result',english)+'; ['+('batch summary' if english else '批次摘要')+'](#adaptation-execution-'+row['id']+') |')
            else:
                lines.append('| '+('Earlier selected record' if english else '旧版选定记录')+' | '+('Actual tool, node ID and complete command pending' if english else '实际工具、nodeid 与完整命令待补')+
                             ' | ['+('Fixed earlier public chapter' if english else '固定旧版公开章节')+'](https://github.com/JittorEcosystem/jittor-ms-swift/blob/'+PRIOR_REVISION+'/docs/validation.md#'+anchor(key)+') |')
            lines.append('')
            for row in task_details:
                detail_source = row['source']
                if english and key == ACTIVATION_OFFLOAD_TASK:
                    detail_source = detail_source.removesuffix('.md') + '.en.md'
                lines += ['<a id="adaptation-execution-'+row['id']+'"></a>', '',
                          '### '+('Selected adapted batch: ' if english else '选定适配批次：')+row['id'], '',
                          ('Actual selected result: ' if english else '实际选定结果：')+detail_field(row,'result',english)+'. '+detail_field(row,'levels',english)+'.', '',
                          ('Configuration: ' if english else '配置：')+'; '.join(detail_field(row,k,english) for k in ('model','input','precision','version'))+'.', '',
                          ('Reference and tolerance: ' if english else '对照与容差：')+detail_field(row,'reference',english)+'.', '',
                          ('Actual tool / command boundary: ' if english else '实际工具 / 命令边界：')+detail_field(row,'tool',english)+'.', '',
                          ('Limit: ' if english else '限制：')+detail_field(row,'limit',english)+'.', '',
                          '['+(('Bounded local evidence' if english else '本地限定证据') if row['source'].startswith('cuda-evidence/') else (('Already-public batch report' if english else '已公开批次报告') if '/git/blobs/' in row['source'] else ('Fixed earlier public task record' if english else '固定旧版公开任务记录')))+']('+detail_source+'). '+
                          ('The raw run logs remain outside this repository; a source link is provenance, not a replacement for execution evidence.' if english else '原始运行日志仓外留存；源码或旧版链接只提供来源，不替代运行原件。'), '']
    lines.extend(execution_lines(english))
    return '\n'.join(lines)+'\n'

def render(update=False):
    from cuda_resource_audit import render as render_cuda_audit

    registry,titles,lock=inputs()
    limits = cuda_4090_limits(titles)
    for english in (False,True):
        suffix='.en' if english else ''
        for name,content in [
            ('support',support(registry,titles,lock,english)),
            ('validation',validation(registry,titles,lock,english)),
            ('cuda-4090-audit',render_cuda_audit(titles,lock,limits,english)),
        ]:
            path=ROOT/'docs'/(name+suffix+'.md')
            if update:path.write_text(content)
            elif path.read_text()!=content:raise ValueError('Stale public '+name+' page: '+path.name)
    return 1+len(titles)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--update',action='store_true');args=p.parse_args()
    print('Validated',render(args.update),'public task rows')
