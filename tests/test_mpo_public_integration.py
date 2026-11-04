"""CUDA regression for mixed preference training through Swift's public RLHF API.

Set the MSW_MPO_* environment variables to run this test. It consumes the
existing 12k native/Jittor traces, then exercises one real update through
``swift.rlhf_main`` with the same cached model and preference row.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import pytest

TEST_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(os.environ.get('MSW_MPO_REPO_ROOT', TEST_ROOT)).resolve()
sys.path[:0] = [str(TEST_ROOT / 'tools'), str(REPO_ROOT / 'tools')]
from mpo_scalar_acceptance import evaluate_scalar_mpo
from runtime_context import runtime


REQUIRED_ENV = (
    'MSW_MPO_MODEL_PATH', 'MSW_MPO_DATA_PATH', 'MSW_MPO_EVIDENCE_DIR',
    'MSW_MPO_TEST_RECEIPT',
)


def _trace(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [row for row in rows if all(key in row for key in ('loss', 'nll_loss', 'grad_norm'))]
    if len(rows) != 12000:
        raise AssertionError(f'{path}: expected 12000 complete optimizer records, got {len(rows)}')
    return rows


def _sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@pytest.mark.skipif(
    any(not os.environ.get(name) for name in REQUIRED_ENV),
    reason='requires the authorized cached-model CUDA MPO integration environment',
)
def test_mpo_12k_trace_and_public_training_step(tmp_path):
    """Validate the existing converged trace and one real public-path update."""
    evidence_dir = Path(os.environ['MSW_MPO_EVIDENCE_DIR'])
    native_path = evidence_dir / 'native-logging.jsonl'
    candidate_path = evidence_dir / 'candidate-logging.jsonl'
    native, candidate = _trace(native_path), _trace(candidate_path)
    trace_result = evaluate_scalar_mpo(
        [row['loss'] for row in native], [row['loss'] for row in candidate],
        [row['nll_loss'] for row in native], [row['nll_loss'] for row in candidate],
        [row['grad_norm'] for row in native], [row['grad_norm'] for row in candidate],
    )
    assert trace_result['plateau'] and trace_result['scalar_parity'], trace_result

    output_dir = tmp_path / 'mpo-public-step'
    output_dir.mkdir()

    with runtime('jittor', 'cuda', 'ms-swift', '4.5.2') as (torch, _jt, identity):
        assert torch.cuda.is_available(), 'candidate public MPO step must use CUDA'
        from swift import RLHFArguments, rlhf_main

        result = rlhf_main(RLHFArguments(
            rlhf_type='dpo', model=os.environ['MSW_MPO_MODEL_PATH'], model_type='qwen2',
            template='qwen', tuner_type='full', dataset=[os.environ['MSW_MPO_DATA_PATH']],
            dataset_shuffle=False, train_dataloader_shuffle=False, split_dataset_ratio=0,
            torch_dtype='float32', fp16=False, bf16=False, attn_impl='eager', max_length=64,
            use_logits_to_keep=False, optim='sgd', learning_rate=1e-5, weight_decay=0.1,
            lr_scheduler_type='constant', max_steps=1, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, dataloader_drop_last=True, dataloader_num_workers=0,
            dataset_num_proc=1, save_strategy='no', report_to=['none'], logging_steps=1,
            gradient_checkpointing=False, load_from_cache_file=False, seed=0, data_seed=0,
            add_version=False, beta=0.1, loss_type=['sigmoid', 'bco_pair', 'sft'],
            loss_weights=[0.8, 0.2, 1.0], rpo_alpha=0.0, output_dir=str(output_dir),
        ))

    assert result.get('global_step') == 1, result
    parameter_info = result.get('model_parameter_info', '')
    trainable = re.search(r'\(([0-9.]+)M Trainable', parameter_info)
    assert trainable and float(trainable.group(1)) > 0, parameter_info
    history = result.get('log_history', [])
    step_logs = [row for row in history if row.get('step') == 1 and 'loss' in row]
    assert step_logs, history
    step_log = step_logs[-1]
    assert math.isfinite(float(step_log['loss']))
    assert math.isfinite(float(step_log.get('grad_norm', float('nan'))))
    assert float(step_log['grad_norm']) > 0
    assert abs(float(step_log['loss']) - float(candidate[0]['loss'])) <= (
        trace_result['loss_atol'] + trace_result['loss_rtol'] * abs(float(candidate[0]['loss']))
    ), (step_log, candidate[0])

    identity['integration_check'] = {
        'entrypoint': 'swift.rlhf_main / RLHFArguments',
        'rlhf_type': 'dpo', 'loss_type': ['sigmoid', 'bco_pair', 'sft'],
        'loss_weights': [0.8, 0.2, 1.0], 'global_step': result['global_step'],
        'model_parameter_info': parameter_info, 'step_log': step_log,
        'trace': trace_result,
        'native_trace_sha256': _sha256(native_path),
        'candidate_trace_sha256': _sha256(candidate_path),
        'test_sha256': _sha256(Path(__file__)),
        'repository_head': __import__('subprocess').check_output(
            ['git', '-C', str(REPO_ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
    }
    receipt_path = Path(os.environ['MSW_MPO_TEST_RECEIPT'])
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(json.dumps(identity, indent=2, sort_keys=True) + '\n')
