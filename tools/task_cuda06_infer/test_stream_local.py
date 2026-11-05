"""Bounded local-weight adaptation of the pinned official Transformers stream test.

The official ``test_stream`` body is loaded from the verified upstream snapshot
and called unchanged. Only its request/model factory and maximum token count
are adapted so this case uses the already-cached local Qwen checkpoint.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = ROOT / 'upstream/snapshot/tests/infer/test_infer.py'
MODEL = Path(os.environ['CUDA06_MODEL'])
RECEIPT = Path(os.environ['CUDA06_RECEIPT'])
OFFICIAL_NODE = 'tests/infer/test_infer.py::test_stream'


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def distribution_receipt(name):
    dist = importlib.metadata.distribution(name)
    root = Path(str(dist._path))
    data = {}
    for filename in ('METADATA', 'RECORD', 'direct_url.json'):
        target = root / filename
        if target.is_file():
            data[filename] = {
                'sha256': digest(target),
                'text': target.read_text() if filename == 'direct_url.json' else None,
            }
    return {'version': dist.version, 'dist_info': str(root), 'files': data}


def test_official_stream_local_qwen():
    from runtime_context import runtime

    result = {
        'status': 'running',
        'official_nodeid': OFFICIAL_NODE,
        'official_test_path': str(OFFICIAL),
        'official_test_sha256': digest(OFFICIAL),
        'official_test_classification': 'locally_adapted_official_test_body_unchanged',
        'model_path': str(MODEL),
        'model_revision': MODEL.name.rsplit('-', 1)[-1],
        'model_weights_sha256': digest(MODEL / 'model.safetensors'),
        'model_config_sha256': digest(MODEL / 'config.json'),
        'tokenizer_sha256': digest(MODEL / 'tokenizer.json'),
        'configuration': {
            'backend': 'transformers', 'runtime_backend': 'jittor', 'device': 'cuda',
            'dtype': 'float32', 'max_batch_size': 1, 'request_count': 1,
            'max_new_tokens': 24, 'temperature': 0, 'stream': True, 'logprobs': True,
            'calls': ['stream', 'stream with use_tqdm'], 'training_steps': 0,
            'network_downloads': False,
        },
        'streams': [],
    }

    try:
        with runtime('jittor', 'cuda', 'ms-swift', '4.5.2') as (torch, jt, identity):
            result['runtime_identity'] = identity
            result['install_receipts'] = {
                name: distribution_receipt(name)
                for name in ('jittor', 'jittor-compat', 'jittor-ms-swift', 'ms-swift', 'transformers')
            }
            official = runpy.run_path(str(OFFICIAL))
            stream_test = official['test_stream']
            test_globals = stream_test.__globals__
            real_prepare = test_globals['_prepare']
            assert callable(real_prepare)
            prepare_calls = []

            def local_prepare(infer_backend):
                assert infer_backend == 'transformers'
                prepare_calls.append(infer_backend)
                from swift.infer_engine import InferRequest, TransformersEngine

                engine = TransformersEngine(
                    str(MODEL),
                    max_batch_size=1,
                    torch_dtype=torch.float32,
                    model_type='qwen2',
                    template_type='qwen2_5',
                    use_hf=True,
                    local_files_only=True,
                )
                parameters = list(engine.model.named_parameters())
                assert parameters, 'model exposes no parameters'
                devices = {}
                non_jittor = []
                for name, parameter in parameters:
                    device = str(parameter.device)
                    devices[device] = devices.get(device, 0) + 1
                    if not isinstance(parameter, jt.Var):
                        non_jittor.append(name)
                assert not non_jittor, 'non-Jittor model parameters: ' + repr(non_jittor[:8])
                assert all(device.split(':', 1)[0] == 'cuda' for device in devices), devices
                result['model_placement'] = {
                    'parameter_tensor_count': len(parameters),
                    'parameter_tensors_by_device': devices,
                    'non_jittor_parameters': 0,
                    'all_parameters_on_cuda': True,
                }

                infer_requests = [InferRequest([{
                    'role': 'user',
                    'content': 'Say hello in one short sentence.',
                }])]
                original_infer = engine.infer

                def tracked_infer(*args, **kwargs):
                    assert len(args[0]) == 1
                    stats = kwargs['metrics'][0]
                    stream_index = len(result['streams'])
                    stream_record = {
                        'use_tqdm': bool(kwargs.get('use_tqdm', False)),
                        'chunks': 0,
                        'text': '',
                        'finish_reasons': [],
                        'logprobs_chunks': 0,
                        'usage': None,
                    }
                    result['streams'].append(stream_record)
                    responses = original_infer(*args, **kwargs)
                    assert len(responses) == 1
                    source = responses[0]

                    class ObservedStream:
                        def __iter__(self):
                            for response in source:
                                if response is not None:
                                    assert len(response.choices) == 1
                                    choice = response.choices[0]
                                    stream_record['chunks'] += 1
                                    stream_record['text'] += choice.delta.content or ''
                                    if choice.finish_reason is not None:
                                        stream_record['finish_reasons'].append(choice.finish_reason)
                                    if choice.logprobs:
                                        stream_record['logprobs_chunks'] += 1
                                    if response.usage is not None:
                                        stream_record['usage'] = {
                                            'prompt_tokens': response.usage.prompt_tokens,
                                            'completion_tokens': response.usage.completion_tokens,
                                            'total_tokens': response.usage.total_tokens,
                                        }
                                yield response
                            assert stream_record['chunks'] > 0, stream_record
                            assert stream_record['text'].strip(), stream_record
                            assert stream_record['finish_reasons'], stream_record
                            assert stream_record['logprobs_chunks'] > 0, stream_record
                            assert stream_record['usage']['completion_tokens'] > 0, stream_record
                            metrics = stats.compute()
                            stream_record['metrics'] = metrics
                            assert metrics['num_generated_tokens'] > 0, metrics
                            assert metrics['num_samples'] == stream_index + 1, metrics

                    return [ObservedStream()]

                engine.infer = tracked_infer
                return engine, infer_requests

            # The pinned test body imports RequestConfig inside the function.
            # Replace only the factory's default generation cap; stream/logprob
            # arguments and both original iteration paths remain unchanged.
            import swift.infer_engine as infer_engine_module
            request_config = infer_engine_module.RequestConfig

            def bounded_request_config(**kwargs):
                return request_config(max_tokens=24, **kwargs)

            infer_engine_module.RequestConfig = bounded_request_config
            # runpy's returned mapping is not guaranteed to be the exact globals
            # mapping captured by its function objects. Patch the function's
            # globals directly so the original test body uses the local model.
            test_globals['_prepare'] = local_prepare
            try:
                stream_test('transformers')
            finally:
                infer_engine_module.RequestConfig = request_config
                test_globals['_prepare'] = real_prepare

            assert prepare_calls == ['transformers'], prepare_calls
            assert len(result['streams']) == 2, result['streams']
        assert result['runtime_identity']['fallback_before'] == result['runtime_identity']['fallback_after']
        result['status'] = 'passed'
    except BaseException as exc:
        result.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        result['python'] = sys.version
        result['task_source_head'] = os.environ.get('CUDA06_SOURCE_HEAD')
        result['job_id'] = os.environ.get('SLURM_JOB_ID')
        RECEIPT.parent.mkdir(parents=True, exist_ok=True)
        RECEIPT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
