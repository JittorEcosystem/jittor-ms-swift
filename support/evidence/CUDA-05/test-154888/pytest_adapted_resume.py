"""Bounded CUDA adaptation of the fixed Swift checkpoint-resume test.

Only test inputs and resource-shaping arguments differ from the upstream test;
the upstream test function and its resume-loss assertion are invoked unchanged.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

UPSTREAM_TEST = Path(os.environ['C05_UPSTREAM_TEST']).resolve()
EXPECTED_UPSTREAM_SHA256 = '8132333fb88ddeb30f5c290f74374d31e214b94b19df13fb553f7a0d38aadde7'
EVIDENCE_PATH = Path(os.environ['C05_EVIDENCE_PATH']).resolve()
MODEL_PATH = Path(os.environ['C05_MODEL_PATH']).resolve()
DATA_PATH = Path(os.environ['C05_DATA_PATH']).resolve()


def test_resume_from_checkpoint_adapted():
    actual_sha256 = hashlib.sha256(UPSTREAM_TEST.read_bytes()).hexdigest()
    assert actual_sha256 == EXPECTED_UPSTREAM_SHA256

    from runtime_context import runtime
    identity = {}
    execution = {'status': 'not_started', 'error': None}
    try:
        with runtime('jittor', 'cuda', 'ms-swift', '4.5.2') as (_, _, identity):
            allocated_cuda = os.environ.get('CUDA_VISIBLE_DEVICES')
            spec = importlib.util.spec_from_file_location('fixed_swift_resume_test', UPSTREAM_TEST)
            upstream = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(upstream)
            # The fixed test sets CUDA_VISIBLE_DEVICES to four devices at import
            # time. Restore Slurm's one-device allocation before invoking it.
            if allocated_cuda is not None:
                os.environ['CUDA_VISIBLE_DEVICES'] = allocated_cuda
            else:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            os.environ.pop('ASCEND_RT_VISIBLE_DEVICES', None)

            # Reuse the existing tiny Llama and six-record local dataset. Keep the
            # checkpoint interval and original upstream assertion; remove only
            # assumptions that require four GPUs, sequence parallel, or network I/O.
            upstream.kwargs = {
                'per_device_train_batch_size': 1,
                'per_device_eval_batch_size': 1,
                'save_steps': 5,
                'logging_steps': 1,
                'report_to': [],
                'gradient_accumulation_steps': 1,
                'num_train_epochs': 1,
                'model': str(MODEL_PATH),
                'model_type': 'llama',
                'template': 'llama',
                'dataset': [str(DATA_PATH)],
                'max_steps': 10,
                'dataset_num_proc': 1,
                'dataloader_num_workers': 0,
                'max_length': 128,
                'packing': False,
                'attn_impl': 'eager',
                'sequence_parallel_size': 1,
            }
            execution['status'] = 'passed'
            upstream.test_resume_from_checkpoint()
    except BaseException as exc:
        execution = {'status': 'failed', 'error': type(exc).__name__ + ': ' + str(exc)}
        raise
    finally:
        EVIDENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        EVIDENCE_PATH.write_text(json.dumps({
            'test_file_sha256': actual_sha256,
            'official_nodeid': 'tests/train/test_resume_from_checkpoint.py::test_resume_from_checkpoint',
            'adapted_nodeid': 'pytest_adapted_resume.py::test_resume_from_checkpoint_adapted',
            'test_function_invoked_unchanged': True,
            'adaptation': 'existing local tiny Llama and train.jsonl; explicit model_type=llama and template=llama, report_to=[] from prior successful C05 arguments; one GPU; no sequence parallel; eager attention; original save/resume schedule and loss-difference assertion unchanged',
            'execution': execution,
            'runtime_identity': identity,
        }, ensure_ascii=False, indent=2) + '\n')
