"""Bounded FP32 CUDA inference evidence; imports tensor runtimes only on Slurm."""
import argparse
from contextlib import nullcontext
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'tools/training'), str(ROOT / 'tools')]
ATOL = RTOL = 5e-4
PROMPT = 'What is 17 multiplied by 23? Answer briefly.'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def worker(args):
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Tensor execution requires a Slurm CUDA compute job')
    from _ecosystem_runner import _import_torch, _configure_tf32
    from protocol_runtime import framework_identity, validate_framework_identity
    from runtime_context import verify_backend, synchronize
    from upstream_inventory import verify_installed
    import numpy as np
    args.output.mkdir(parents=True, exist_ok=False)
    record = dict(status='running', backend=args.backend, job_id=os.environ['SLURM_JOB_ID'],
                  node=os.environ.get('SLURMD_NODENAME'), prompt=PROMPT, max_tokens=4,
                  dtype='float32', attn_impl='eager', template_type='qwen2_5', atol=ATOL, rtol=RTOL)
    record['integration_commit'] = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    record['worker_sha256'] = digest(Path(__file__))
    try:
        torch = _import_torch(args.backend)
        jt = __import__('jittor') if args.backend == 'jittor' else None
        verify_backend(torch, args.backend, jt)
        config = json.loads((ROOT / 'compatibility.json').read_text())
        recipe = {name: metadata.version(name) for name in config['recipe_versions']}
        if recipe != config['recipe_versions']:
            raise ValueError('Installed recipe differs from pinned versions')
        frameworks = framework_identity() if jt else None
        swift_path = Path(importlib.util.find_spec('swift').origin).resolve().parent
        sources = verify_installed(swift_path)
        record['identity'] = dict(recipe=recipe, framework_identity=frameworks,
                                  swift_path=str(swift_path), swift_sha256=sources,
                                  torch_file=torch.__file__, torch_version=torch.__version__,
                                  torch_distribution_version=metadata.version('torch'))
        if not jt:
            record['identity']['native_extension_sha256'] = digest(Path(torch._C.__file__))
        before = int(jt.core.backend_fallback_count()) if jt else None
        scope = jt.runtime.scope(use_cuda=1, backend_fallback='error') if jt else nullcontext()
        with scope:
            record['tf32'] = _configure_tf32(torch, 'cuda')
            record['hardware'] = torch.cuda.get_device_name()

            def array(value):
                synchronize(torch, jt, 'cuda')
                if jt:
                    if not isinstance(value, jt.Var) or value.location() != 'device':
                        raise RuntimeError('Tensor is not physically resident on CUDA')
                elif value.device.type != 'cuda':
                    raise RuntimeError('Native tensor is not on CUDA')
                result = value.detach().float().cpu().numpy().copy()
                if not np.isfinite(result).all():
                    raise ValueError('Nonfinite tensor')
                return result

            if float(array(torch.ones(2, device='cuda').sum())) != 2:
                raise ValueError('CUDA probe failed')
            from swift import TransformersEngine
            from swift.infer_engine import InferRequest, RequestConfig
            record['model_files'] = {p.name: digest(p) for p in sorted(args.model.glob('*'))
                                     if p.is_file() and (p.suffix in ('.json', '.safetensors'))}
            engine = TransformersEngine(str(args.model), model_type='qwen2',
                                        torch_dtype=torch.float32, device_map={'': 0},
                                        attn_impl='eager', use_hf=True, max_batch_size=1,
                                        template_type='qwen2_5')
            model = engine.model.eval()
            params = {}
            for name, value in model.named_parameters():
                if value.dtype != torch.float32:
                    raise ValueError('Model parameter is not FP32: ' + name)
                data = array(value)
                params[name] = dict(shape=list(data.shape), sha256=hashlib.sha256(data.tobytes()).hexdigest())
            record['parameters'] = params
            record['parameter_count'] = sum(int(np.prod(v['shape'])) for v in params.values())
            record['stage'] = 'complete_parameters_verified'
            (args.output / 'progress.json').write_text(json.dumps(record, indent=2) + '\n')
            messages = [{'role': 'user', 'content': PROMPT}]
            responses = engine.infer([InferRequest(messages=messages)],
                                     request_config=RequestConfig(temperature=0, max_tokens=4))
            response = responses[0]
            record['public_response'] = dict(content=response.choices[0].message.content,
                                            finish_reason=response.choices[0].finish_reason,
                                            completion_tokens=response.usage.completion_tokens)
            if not 0 < response.usage.completion_tokens <= 4:
                raise ValueError('Public inference exceeded bounded token count')
            # Public tokenizer and model APIs: raw prompt is identical on both runtimes.
            tokenizer = engine.template.tokenizer
            ids = tokenizer(PROMPT, return_tensors='pt')['input_ids'].to('cuda')
            record['input_ids'] = ids.cpu().tolist()
            arrays, tokens, lengths = {}, [], []
            current, past = ids, None
            with torch.no_grad():
                generated = model.generate(ids, do_sample=False, max_new_tokens=4, use_cache=True)
                record['generate_ids'] = generated.cpu().tolist()
                for step in range(4):
                    output = model(input_ids=current, past_key_values=past, use_cache=True)
                    logits = output.logits[:, -1, :]
                    arrays[f'logits/{step}'] = array(logits)
                    full = model(input_ids=ids, use_cache=False).logits[:, -1, :]
                    arrays[f'full_logits/{step}'] = array(full)
                    past = output.past_key_values
                    length = int(past.get_seq_length())
                    lengths.append(length)
                    if length != int(ids.shape[1]):
                        raise ValueError('KV cache length did not grow with prefix')
                    if len(past) != model.config.num_hidden_layers:
                        raise ValueError('KV cache does not cover every layer')
                    for layer in range(len(past)):
                        for kind, value in zip(('k', 'v'), past[layer]):
                            arrays[f'cache/{step}/{layer}/{kind}'] = array(value)
                    next_id = logits.argmax(dim=-1, keepdim=True)
                    tokens.append(int(next_id.item()))
                    ids = torch.cat((ids, next_id), dim=1)
                    current = next_id
                    (args.output / 'warmup-complete').write_text(str(step) + '\n')
            record.update(greedy_tokens=tokens, cache_lengths=lengths,
                          cache_layers=model.config.num_hidden_layers)
            if record['generate_ids'][0][len(record['input_ids'][0]):] != tokens:
                raise ValueError('Public model.generate disagrees with incremental greedy')
            np.savez(args.output / 'arrays.npz', **arrays)
            record['self_cache'] = {}
            for step in range(4):
                left, right = arrays[f'logits/{step}'], arrays[f'full_logits/{step}']
                record['self_cache'][str(step)] = float(np.max(np.abs(left - right)))
                if not np.allclose(left, right, atol=ATOL, rtol=RTOL):
                    raise ValueError('Incremental logits differ from full-prefix recomputation')
            synchronize(torch, jt, 'cuda')
        if verify_installed(swift_path) != sources:
            raise ValueError('Swift installed source changed')
        if jt:
            record['fallback_before'] = before
            record['fallback_after'] = int(jt.core.backend_fallback_count())
            if record['fallback_after'] != before:
                raise ValueError('Backend fallback occurred')
            validate_framework_identity(frameworks, config['framework_source_commit'])
        record['status'] = 'worker_pass'
    except BaseException as error:
        record.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        (args.output / 'result.json').write_text(json.dumps(record, indent=2, default=str) + '\n')


def compare(args):
    import numpy as np
    oracle = json.loads((args.oracle / 'result.json').read_text())
    candidate = json.loads((args.candidate / 'result.json').read_text())
    report = dict(status='failed', atol=ATOL, rtol=RTOL, comparisons={})
    try:
        for record in (oracle, candidate):
            if record['status'] != 'worker_pass':
                raise ValueError('A runtime worker failed')
        for name in ('model_files', 'parameters', 'parameter_count', 'input_ids', 'generate_ids',
                     'greedy_tokens', 'cache_lengths', 'cache_layers', 'public_response', 'tf32'):
            if oracle[name] != candidate[name]:
                raise ValueError('Cross-runtime mismatch: ' + name)
        with np.load(args.oracle / 'arrays.npz') as left, np.load(args.candidate / 'arrays.npz') as right:
            if set(left.files) != set(right.files):
                raise ValueError('Tensor evidence coverage differs')
            for name in left.files:
                a, b = left[name], right[name]
                passed = a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                passed = bool(passed and np.allclose(a, b, atol=ATOL, rtol=RTOL))
                report['comparisons'][name] = dict(passed=passed, shape=list(a.shape),
                                                  max_abs=float(np.max(np.abs(a - b))))
            if not all(item['passed'] for item in report['comparisons'].values()):
                raise ValueError('Numerical parity failed')
        report.update(status='pass', parameter_count=candidate['parameter_count'],
                      greedy_tokens=candidate['greedy_tokens'], public_response=candidate['public_response'])
    except BaseException as error:
        report.update(error_type=type(error).__name__, error=str(error))
        raise
    finally:
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('worker')
    run.add_argument('--backend', choices=('torch', 'jittor'), required=True)
    run.add_argument('--model', type=Path, required=True)
    run.add_argument('--output', type=Path, required=True)
    diff = sub.add_parser('compare')
    diff.add_argument('--oracle', type=Path, required=True)
    diff.add_argument('--candidate', type=Path, required=True)
    diff.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    (worker if options.command == 'worker' else compare)(options)
