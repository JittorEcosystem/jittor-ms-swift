"""Local-checkpoint adaptation of the official LoRA merge/export smoke case.

The pinned official case trains two steps before exporting. This bounded
acceptance reuses the already-existing CUDA-16 Qwen2-0.5B LoRA checkpoint,
then exercises the official export_main and infer_main entry points.
"""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_TEST = ROOT / 'upstream/snapshot/tests/export/test_quant.py'
OFFICIAL_NODEID = 'tests/export/test_quant.py::test_lora_merge_export_minimal'
BASE_MODEL = Path(os.environ['CUDA06_BASE_MODEL'])
ADAPTER = Path(os.environ['CUDA06_ADAPTER'])
SAMPLE_DATASET = Path(os.environ['CUDA06_SAMPLE_DATASET'])
MERGED_DIR = Path(os.environ['CUDA06_MERGED_DIR'])
RESULT_PATH = Path(os.environ['CUDA06_INFER_RESULT'])
RECEIPT_PATH = Path(os.environ['CUDA06_RECEIPT'])
LOGIT_ATOL = 3e-4
PROMPT = 'word47 word4 word25'


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def distribution_receipt(name):
    dist = importlib.metadata.distribution(name)
    root = Path(str(dist._path))
    files = {}
    for filename in ('METADATA', 'RECORD', 'direct_url.json'):
        path = root / filename
        if path.is_file():
            files[filename] = {
                'sha256': sha256(path),
                'text': path.read_text() if filename == 'direct_url.json' else None,
            }
    return {'version': dist.version, 'dist_info': str(root), 'files': files}


def assert_jittor_cuda_model(engine, jt, label):
    parameters = list(engine.model.named_parameters())
    assert parameters, f'{label} exposes no named model parameters'
    non_jittor = [name for name, value in parameters if not isinstance(value, jt.Var)]
    devices = {}
    for name, value in parameters:
        device = str(value.device)
        devices[device] = devices.get(device, 0) + 1
        assert device.split(':', 1)[0] == 'cuda', (label, name, device)
    assert not non_jittor, (label, non_jittor[:8])
    return {
        'parameter_count': len(parameters),
        'parameter_devices': devices,
        'non_jittor_parameters': len(non_jittor),
    }


def prompt_inputs(engine, torch):
    processor = engine.template.processor
    tokenizer = getattr(processor, 'tokenizer', processor)
    inputs = tokenizer(PROMPT, return_tensors='pt')
    return {name: value.to('cuda:0') for name, value in inputs.items()}


def model_logits(engine, torch, jt):
    inputs = prompt_inputs(engine, torch)
    with torch.no_grad():
        output = engine.model(**inputs)
    jt.sync_all()
    logits = output.logits
    if hasattr(logits, 'numpy'):
        array = np.asarray(logits.numpy())
    else:
        array = np.asarray(logits.detach().cpu().numpy())
    assert array.ndim == 3 and array.shape[0] == 1, array.shape
    assert np.isfinite(array).all(), 'model logits contain NaN or Inf'
    return array[:, -1, :], {
        'shape': list(array[:, -1, :].shape),
        'finite': True,
        'input_ids': inputs['input_ids'].numpy().tolist(),
    }


def generate_one(engine, torch, jt, InferRequest, RequestConfig, label):
    request = InferRequest([{'role': 'user', 'content': PROMPT}])
    responses = engine.infer(
        [request], request_config=RequestConfig(temperature=0, max_tokens=16))
    jt.sync_all()
    assert len(responses) == 1, (label, len(responses))
    response = responses[0]
    assert len(response.choices) == 1, (label, len(response.choices))
    choice = response.choices[0]
    text = choice.message.content or ''
    assert text.strip(), (label, text)
    assert choice.finish_reason, (label, choice.finish_reason)
    return {
        'text': text,
        'finish_reason': choice.finish_reason,
        'usage': None if response.usage is None else {
            'prompt_tokens': response.usage.prompt_tokens,
            'completion_tokens': response.usage.completion_tokens,
            'total_tokens': response.usage.total_tokens,
        },
    }


def test_existing_lora_merge_export_and_infer():
    from runtime_context import runtime

    receipt = {
        'status': 'running',
        'official_nodeid': OFFICIAL_NODEID,
        'official_test_path': str(OFFICIAL_TEST),
        'official_test_sha256': sha256(OFFICIAL_TEST),
        'test_classification': 'adapted_official_export_and_infer_workflow_existing_checkpoint_replaces_training',
        'source_head': os.environ.get('CUDA06_SOURCE_HEAD'),
        'base_model': str(BASE_MODEL),
        'adapter_checkpoint': str(ADAPTER),
        'sample_dataset': str(SAMPLE_DATASET),
        'base_model_sha256': sha256(BASE_MODEL / 'model.safetensors'),
        'adapter_config_sha256': sha256(ADAPTER / 'adapter_config.json'),
        'adapter_weights_sha256': sha256(ADAPTER / 'adapter_model.safetensors'),
        'sample_sha256': sha256(SAMPLE_DATASET),
        'configuration': {
            'backend': 'jittor', 'device': 'cuda', 'dtype': 'float32',
            'model_type': 'qwen2', 'template': 'qwen', 'merge_lora': True,
            'training_steps': 0, 'new_samples': False, 'downloads': False,
            'comparison': 'adapter versus merged model logits for the identical one-row prompt',
            'logit_atol': LOGIT_ATOL,
        },
        'outputs': {},
    }

    try:
        assert BASE_MODEL.is_dir(), BASE_MODEL
        assert (ADAPTER / 'adapter_config.json').is_file(), ADAPTER
        assert (ADAPTER / 'adapter_model.safetensors').is_file(), ADAPTER
        assert SAMPLE_DATASET.is_file(), SAMPLE_DATASET
        assert not MERGED_DIR.exists(), f'refusing to reuse existing export directory: {MERGED_DIR}'
        assert os.environ.get('HF_HUB_OFFLINE') == '1'
        assert os.environ.get('MODELSCOPE_OFFLINE') == '1'

        with runtime('jittor', 'cuda', 'ms-swift', '4.5.2') as (torch, jt, identity):
            receipt['runtime_identity'] = identity
            receipt['install_receipts'] = {
                name: distribution_receipt(name)
                for name in ('jittor', 'jittor-compat', 'jittor-ms-swift', 'ms-swift', 'transformers')
            }

            from swift import ExportArguments, InferArguments, export_main, infer_main
            from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine

            adapter_engine = TransformersEngine(
                str(BASE_MODEL),
                adapters=str(ADAPTER),
                max_batch_size=1,
                torch_dtype=torch.float32,
                model_type='qwen2',
                template_type='qwen',
                use_hf=True,
                local_files_only=True,
            )
            receipt['adapter_model_placement'] = assert_jittor_cuda_model(
                adapter_engine, jt, 'base plus adapter')
            adapter_logits, adapter_logits_info = model_logits(adapter_engine, torch, jt)
            receipt['adapter_logits'] = adapter_logits_info
            receipt['adapter_generation'] = generate_one(
                adapter_engine, torch, jt, InferRequest, RequestConfig, 'base plus adapter')

            # This is the official export entry point/configuration with local,
            # explicit identity fields added for offline reproducibility.
            export_main(ExportArguments(
                model=str(BASE_MODEL),
                adapters=str(ADAPTER),
                model_type='qwen2',
                template='qwen',
                torch_dtype='float32',
                merge_lora=True,
                output_dir=str(MERGED_DIR),
                exist_ok=True,
            ))
            del adapter_engine
            gc.collect()
            jt.gc()

            assert MERGED_DIR.is_dir(), MERGED_DIR
            config_path = MERGED_DIR / 'config.json'
            weight_paths = sorted(MERGED_DIR.glob('*.safetensors'))
            assert config_path.is_file(), f'merged config missing: {config_path}'
            assert weight_paths, f'merged safetensors weights missing: {MERGED_DIR}'
            assert not (MERGED_DIR / 'adapter_config.json').exists(), 'adapter config leaked into merged export'
            assert not (MERGED_DIR / 'adapter_model.safetensors').exists(), 'adapter weights leaked into merged export'
            receipt['outputs']['merged_config'] = {
                'path': str(config_path), 'sha256': sha256(config_path),
            }
            receipt['outputs']['merged_weights'] = [
                {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha256(path)}
                for path in weight_paths
            ]

            merged_engine = TransformersEngine(
                str(MERGED_DIR),
                max_batch_size=1,
                torch_dtype=torch.float32,
                model_type='qwen2',
                template_type='qwen',
                use_hf=True,
                local_files_only=True,
            )
            receipt['merged_model_placement'] = assert_jittor_cuda_model(
                merged_engine, jt, 'independently loaded merged model')
            merged_logits, merged_logits_info = model_logits(merged_engine, torch, jt)
            assert adapter_logits.shape == merged_logits.shape, (adapter_logits.shape, merged_logits.shape)
            max_abs = float(np.max(np.abs(adapter_logits - merged_logits)))
            assert max_abs <= LOGIT_ATOL, {
                'max_abs_logit_difference': max_abs, 'atol': LOGIT_ATOL,
            }
            receipt['merged_logits'] = merged_logits_info
            receipt['adapter_vs_merged_logits'] = {
                'shape': list(adapter_logits.shape),
                'max_abs_difference': max_abs,
                'atol': LOGIT_ATOL,
                'passed': True,
            }
            receipt['merged_generation'] = generate_one(
                merged_engine, torch, jt, InferRequest, RequestConfig, 'merged model')
            del merged_engine
            gc.collect()
            jt.gc()

            RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
            result = infer_main(InferArguments(
                model=str(MERGED_DIR),
                model_type='qwen2',
                template='qwen',
                torch_dtype='float32',
                infer_backend='transformers',
                val_dataset=[str(SAMPLE_DATASET)],
                val_dataset_sample=1,
                max_batch_size=1,
                max_new_tokens=16,
                temperature=0,
                stream=False,
                result_path=str(RESULT_PATH),
            ))
            assert result and len(result) == 1, result
            assert RESULT_PATH.is_file(), RESULT_PATH
            records = [json.loads(line) for line in RESULT_PATH.read_text().splitlines() if line.strip()]
            assert len(records) == 1, records
            assert str(records[0].get('response', '')).strip(), records[0]
            receipt['official_infer_main'] = {
                'result_count': len(records),
                'response': records[0]['response'],
                'result_path': str(RESULT_PATH),
                'result_sha256': sha256(RESULT_PATH),
            }

        receipt['status'] = 'passed'
    except BaseException as exc:
        receipt.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        receipt['python'] = sys.version
        receipt['job_id'] = os.environ.get('SLURM_JOB_ID')
        receipt['source_head'] = os.environ.get('CUDA06_SOURCE_HEAD')
        RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT_PATH.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n')
