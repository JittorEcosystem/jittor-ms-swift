"""CUDA-only public Swift NEFTune three-step measurement.

Run separately in the independent Torch oracle and Jittor shim environments on
one Slurm CUDA node. The candidate's real public Trainer hook noise is captured
and replayed unchanged in the native oracle for numerical comparison.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import random
import sys
from datetime import datetime, timezone
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'tools' / 'training'))
UPSTREAM_COMMIT = 'ff5128777dd3dc5538f1a95fbcc29442c327d7d2'
OFFICIAL_TRAIN_SHA256 = 'e661b07c9c2e754478145f23645aa67f004e5e631dc1e94cd921e6e317284e29'
MODEL_FILE_HASHES = {
    'config.json': 'b2388df676bbbe4f6aae6b617bdfa6e7c471c7a5b23862baae3dfbf85a5fe9ef',
    'model.safetensors': '9cd8fc8c85a197b8c551d6b931b5709fe2611889d6b44945876472fecdf77cad',
    'tokenizer.json': 'f7c9b2dba4a296b1aa76c16a34b8225c0c118978400d4bb66bff0902d702f5b8',
    'tokenizer_config.json': '80d64fccf954f022eb43b7425eb45a133cbb92c76a5f24d4cea6dbe3d45548d9',
    'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910',
    'merges.txt': '599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3',
    'generation_config.json': '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8',
}
DATASET_SHA256 = 'a187929eb0f6d1249ff3bda8f3ecd61ebf1b90405631855fc4f82c1861399092'

REC = {'arrays': {}, 'entries': {}, 'steps': [], 'noise': [], 'batches': [], 'logs': []}
TORCH = None
BACKEND = None
MODE = None
STATE = None
NOISE_INPUT = None
ORIGINAL_HOOK = None


def _numpy(value):
    value = value.detach()
    if hasattr(value, 'sync'):
        value.sync()
    value = value.cpu()
    if hasattr(value, 'sync'):
        value.sync()
    return np.array(value.numpy(), copy=True)


def _put(key, value):
    if value is None:
        REC['entries'][key] = None
        return
    if hasattr(value, 'detach') and not key.endswith('/step'):
        if BACKEND == 'jittor':
            value.sync()
            if value.location() != 'device':
                raise AssertionError('candidate tensor is not physically CUDA-resident: ' + key)
        elif getattr(getattr(value, 'device', None), 'type', None) != 'cuda':
            raise AssertionError('oracle measurement tensor is not CUDA-resident: ' + key)
    data = _numpy(value) if hasattr(value, 'detach') else np.asarray(value)
    if data.dtype.kind in 'fc' and not np.isfinite(data).all():
        raise AssertionError('nonfinite measurement: ' + key)
    REC['arrays'][key] = data
    REC['entries'][key] = {'array': key, 'dtype': str(data.dtype), 'shape': list(data.shape),
                           'numel': int(data.size)}


def _hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _call_hook_capture_noise(torch, module, inputs, output):
    """Run the pinned hook and capture the tensor filled by its uniform_ call.

    Measuring ``hook_output - output`` is not a valid sample of the injected
    noise: float32 addition followed by subtraction can move the apparent
    delta by many ulps when the embedding value is much larger than the noise.
    Intercept the hook's one in-place sampler call instead, and restore the
    tensor method even when the hook raises.
    """
    tensor_type = type(output)
    own_uniform = tensor_type.__dict__.get('uniform_')
    native_uniform = getattr(tensor_type, 'uniform_', None)
    if native_uniform is None:
        raise AssertionError('embedding tensor does not expose uniform_')
    captured = []
    bounds = []

    def scalar_metadata(value):
        if hasattr(value, 'detach'):
            data = _numpy(value)
        else:
            data = np.asarray(value)
        return {'value': data.tolist(), 'dtype': str(data.dtype),
                'shape': list(data.shape)}

    def capture_uniform(tensor, *args, **kwargs):
        lower = args[0] if len(args) > 0 else kwargs.get('a', kwargs.get('low', 0.0))
        upper = args[1] if len(args) > 1 else kwargs.get('b', kwargs.get('high', 1.0))
        # Preserve the public hook's intermediate scalar dtypes as evidence.
        # This inspects its caller frame without changing any values or calls.
        import inspect
        caller = inspect.currentframe().f_back
        hook_locals = caller.f_locals
        intermediates = {}
        for name in ('dims', 'mag_norm'):
            if name in hook_locals:
                intermediates[name] = scalar_metadata(hook_locals[name])
        try:
            default_dtype = str(torch.get_default_dtype())
        except Exception:
            default_dtype = 'unavailable'
        hook_torch = ORIGINAL_HOOK.__globals__.get('torch')
        hook_sqrt = getattr(hook_torch, 'sqrt', None)
        sqrt_identity = {
            'hook_torch_module': getattr(hook_torch, '__name__', type(hook_torch).__name__),
            'same_torch_module': hook_torch is torch,
            'callable_type': type(hook_sqrt).__name__,
            'callable_module': getattr(hook_sqrt, '__module__', ''),
            'callable_name': getattr(hook_sqrt, '__qualname__', getattr(hook_sqrt, '__name__', '')),
        }
        try:
            import jittor as _jt
            from jittor.compat.torch.context import get_install_context
            target_default_dtype = str(get_install_context(_jt).target_namespace.get_default_dtype())
        except Exception as exc:
            target_default_dtype = 'unavailable:' + type(exc).__name__
        bounds.append({'lower': scalar_metadata(lower),
                       'upper': scalar_metadata(upper),
                       'hook_intermediates': intermediates,
                       'torch_default_dtype': default_dtype,
                       'target_default_dtype': target_default_dtype,
                       'sqrt_identity': sqrt_identity})
        result = native_uniform(tensor, *args, **kwargs)
        captured.append(_numpy(tensor))
        return result

    native_sqrt = getattr(torch, 'sqrt', None)
    sqrt_source_identity = {
        'callable_type': type(native_sqrt).__name__,
        'callable_module': getattr(native_sqrt, '__module__', ''),
        'callable_name': getattr(native_sqrt, '__qualname__', getattr(native_sqrt, '__name__', '')),
    }
    sqrt_calls = []
    if native_sqrt is not None:
        def capture_sqrt(value, *args, **kwargs):
            result = native_sqrt(value, *args, **kwargs)
            sqrt_calls.append({'input': scalar_metadata(value),
                               'output': scalar_metadata(result),
                               'source_callable': sqrt_source_identity})
            return result
        torch.sqrt = capture_sqrt
    tensor_type.uniform_ = capture_uniform
    try:
        result = ORIGINAL_HOOK(module, inputs, output)
    finally:
        if native_sqrt is not None:
            torch.sqrt = native_sqrt
        if own_uniform is None:
            delattr(tensor_type, 'uniform_')
        else:
            tensor_type.uniform_ = own_uniform
    if len(captured) != 1:
        raise AssertionError(f'pinned NEFTune hook made {len(captured)} uniform_ calls; expected exactly one')
    if bounds:
        bounds[0]['sqrt_calls'] = sqrt_calls
    return result, captured[0], bounds[0]


def _native_noise_probe(torch):
    """Exercise the pinned HF hook directly in train/eval/deactivated states."""
    emb = torch.nn.Embedding(32, 16).cuda()
    ids = torch.tensor([[1, 3, 7, 9], [2, 4, 6, 8]], dtype=torch.long).cuda()
    emb.neftune_noise_alpha = 5.0
    emb.train()
    raw = emb(ids)
    _, da, _ = _call_hook_capture_noise(torch, emb, (ids,), raw)
    _, db, _ = _call_hook_capture_noise(torch, emb, (ids,), raw)
    bound = 5.0 / np.sqrt(raw.size(1) * raw.size(2))
    tol = float(np.spacing(np.asarray(bound, dtype=da.dtype)))
    if not np.isfinite(da).all() or np.max(np.abs(da)) <= 0 or np.max(np.abs(da)) > bound + tol:
        raise AssertionError('NEFTune train hook noise outside expected bound')
    if np.array_equal(da, db):
        raise AssertionError('NEFTune train hook did not produce independent random noise')
    emb.eval()
    raw_eval = emb(ids)
    eval_out = ORIGINAL_HOOK(emb, (ids,), raw_eval)
    if not np.array_equal(_numpy(raw_eval), _numpy(eval_out)):
        raise AssertionError('NEFTune hook changed eval-mode embedding output')
    emb.train()
    handle = emb.register_forward_hook(ORIGINAL_HOOK)
    handle.remove()
    raw_off = emb(ids)
    if not np.array_equal(_numpy(raw), _numpy(raw_off)):
        raise AssertionError('deactivated embedding baseline changed')
    return {'alpha': 5.0, 'shape': list(da.shape), 'bound': float(bound),
            'max_abs_noise': float(np.max(np.abs(da))), 'noise_std': float(da.std()),
            'independent_draws_differ': True, 'eval_unchanged': True,
            'deactivated_unchanged': True}


def bound_probe(args):
    """Short compute-node probe of the exact official hook scalar bounds."""
    global ORIGINAL_HOOK
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('Must run inside Slurm allocation on CUDA compute node')
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    phase_start = time.monotonic()
    receipt = {
        'task_id': 'CUDA-16', 'phase': 'official-hook-uniform-bound-probe',
        'job_id': os.environ['SLURM_JOB_ID'], 'node': os.environ['SLURMD_NODENAME'],
        'started_at': started_at, 'source_commit': os.environ.get('CUDA16_SOURCE_COMMIT', ''),
        'model_config_path': str(args.model_config.resolve()),
        'sequence_length': args.sequence_length, 'alpha': args.alpha,
    }
    policy = ExitStack()
    try:
        config_path = args.model_config.resolve()
        if _hash(config_path) != MODEL_FILE_HASHES['config.json']:
            raise ValueError('fixed Qwen2 config hash mismatch')
        config = json.loads(config_path.read_text())
        hidden_size = int(config['hidden_size'])
        receipt['model_config_sha256'] = _hash(config_path)
        receipt['hidden_size'] = hidden_size
        receipt['config_read_seconds'] = time.monotonic() - phase_start

        env_start = time.monotonic()
        from _ecosystem_runner import _configure_tf32, _import_torch
        torch = _import_torch('jittor')
        _configure_tf32(torch, 'cuda')
        import jittor as jt
        policy.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback='error'))
        if not torch.cuda.is_available():
            raise RuntimeError('candidate CUDA unavailable')
        import transformers
        if transformers.__version__ != '4.56.2':
            raise RuntimeError('installed Transformers differs from approved 4.56.2')
        trainer_utils = importlib.import_module('transformers.trainer_utils')
        ORIGINAL_HOOK = trainer_utils.neftune_post_forward_hook
        if not callable(ORIGINAL_HOOK):
            raise RuntimeError('pinned Transformers NEFTune hook is not callable')
        receipt['environment_import_and_jittor_core_seconds'] = time.monotonic() - env_start
        receipt['transformers_version'] = transformers.__version__
        receipt['hook_source_path'] = str(Path(ORIGINAL_HOOK.__code__.co_filename).resolve())
        receipt['hook_source_sha256'] = _hash(receipt['hook_source_path'])
        receipt['gpu_name'] = torch.cuda.get_device_name(0)
        receipt['python'] = sys.version
        receipt['jittor_version'] = getattr(jt, '__version__', 'unknown')
        receipt['jittor_source_path'] = str(Path(jt.__file__).resolve())
        receipt['jittor_home'] = os.environ.get('JITTOR_HOME')
        receipt['build_cache_name'] = os.environ.get('JT_BUILD_CACHE_NAME')
        receipt['cuda_archs'] = os.environ.get('JT_BUILD_CUDA_ARCHS')
        receipt['nvcc_path'] = os.environ.get('nvcc_path')
        receipt['fallback_start'] = int(jt.core.backend_fallback_count())

        class ProbeEmbedding:
            training = True
            neftune_noise_alpha = args.alpha

        dims = (args.sequence_length, hidden_size)
        probe_output = torch.zeros((1, *dims), dtype=torch.float32, device='cuda:0')
        sample_start = time.monotonic()
        theoretical_bound = args.alpha / math.sqrt(args.sequence_length * hidden_size)
        draws = []
        for seed in range(args.seed, args.seed + args.draws):
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            _, sample, uniform_bounds = _call_hook_capture_noise(
                torch, ProbeEmbedding(), (), probe_output)
            sample = np.asarray(sample)
            tolerance = float(np.spacing(np.asarray(theoretical_bound, dtype=sample.dtype)))
            low = float(np.asarray(uniform_bounds['lower']['value']).item())
            high = float(np.asarray(uniform_bounds['upper']['value']).item())
            sample_min = float(np.min(sample))
            sample_max = float(np.max(sample))
            max_abs = max(abs(sample_min), abs(sample_max))
            flat = sample.reshape(-1)
            max_index = int(np.argmax(np.abs(flat)))
            actual_bounds_match = (abs(low + theoretical_bound) <= tolerance and
                                   abs(high - theoretical_bound) <= tolerance)
            sample_within_bound = max_abs <= theoretical_bound + tolerance
            draws.append({
                'seed': seed, 'uniform_bounds': uniform_bounds,
                'noise_min': sample_min, 'noise_max': sample_max,
                'noise_max_abs': max_abs, 'noise_max_abs_index': max_index,
                'noise_max_abs_coordinate': [int(i) for i in np.unravel_index(max_index, sample.shape)],
                'noise_outside_bound_count': int(np.count_nonzero(
                    np.abs(sample) > theoretical_bound + tolerance)),
                'uniform_bounds_match_theory': bool(actual_bounds_match),
                'sample_within_theoretical_bound': bool(sample_within_bound),
                'noise_sample_prefix': flat[:16].tolist(),
            })
        worst = max(draws, key=lambda draw: draw['noise_max_abs'])
        all_bounds_match = all(draw['uniform_bounds_match_theory'] for draw in draws)
        all_samples_within = all(draw['sample_within_theoretical_bound'] for draw in draws)
        receipt.update({
            'hook_call_seconds': time.monotonic() - sample_start,
            'seed_start': args.seed, 'draw_count': args.draws, 'draws': draws,
            'output_shape': list(probe_output.shape), 'output_dtype': str(probe_output.dtype),
            'output_device': str(probe_output.device),
            'theoretical_bound': float(theoretical_bound),
            'bound_tolerance': float(np.spacing(np.asarray(theoretical_bound, dtype=np.float32))),
            'worst_draw': worst['seed'], 'noise_max_abs': worst['noise_max_abs'],
            'noise_min': worst['noise_min'], 'noise_max': worst['noise_max'],
            'noise_max_abs_coordinate': worst['noise_max_abs_coordinate'],
            'noise_outside_bound_count': sum(draw['noise_outside_bound_count'] for draw in draws),
            'uniform_bounds_match_theory': bool(all_bounds_match),
            'sample_within_theoretical_bound': bool(all_samples_within),
            'fallback_end': int(jt.core.backend_fallback_count()),
            'status': 'pass' if all_bounds_match and all_samples_within else 'bound_mismatch',
        })
    except BaseException as exc:
        receipt['status'] = 'probe_error'
        receipt['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        policy.close()
        receipt['finished_at'] = datetime.now(timezone.utc).isoformat()
        receipt['elapsed_seconds'] = time.monotonic() - phase_start
        output_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
        print(json.dumps(receipt, sort_keys=True))


def _install_observer(torch, backend, mode, state, noise_input):
    global ORIGINAL_HOOK, NOISE_INPUT
    import transformers.trainer as hf_trainer
    if hf_trainer.neftune_post_forward_hook is not ORIGINAL_HOOK:
        raise RuntimeError('Trainer NEFTune hook changed after preflight resolution')
    NOISE_INPUT = None
    if mode == 'replay':
        if not noise_input:
            raise ValueError('replay mode requires the candidate noise archive')
        with np.load(noise_input, allow_pickle=False) as z:
            NOISE_INPUT = [np.array(z[f'noise/{i}'], copy=True)
                           for i in range(sum(1 for k in z.files if k.startswith('noise/')))]

    def observed_hook(module, inputs, output):
        if not module.training:
            return ORIGINAL_HOOK(module, inputs, output)
        if BACKEND == 'jittor':
            output.sync()
            if output.location() != 'device':
                raise AssertionError('candidate embedding output is not CUDA-resident')
        elif output.device.type != 'cuda':
            raise AssertionError('oracle embedding output is not CUDA-resident')
        alpha = float(module.neftune_noise_alpha)
        if alpha != 5.0:
            raise AssertionError(f'public Trainer attached unexpected NEFTune alpha={alpha}')
        index = len(REC['noise'])
        if mode == 'capture':
            result, noise_array, uniform_bounds = _call_hook_capture_noise(
                torch, module, inputs, output)
        else:
            if index >= len(NOISE_INPUT):
                raise AssertionError('candidate noise archive ended before native training')
            recorded = NOISE_INPUT[index]
            noise_tensor = torch.from_numpy(recorded).to(device=output.device, dtype=output.dtype)
            if list(noise_tensor.shape) != list(output.shape):
                raise AssertionError('oracle replay noise shape differs from embedding output')
            noise = noise_tensor
            result = output + noise
            noise_array = _numpy(noise)
            uniform_bounds = None
        bound = alpha / np.sqrt(output.size(1) * output.size(2))
        max_abs = float(np.max(np.abs(noise_array)))
        tol = float(np.spacing(np.asarray(bound, dtype=noise_array.dtype)))
        if not np.isfinite(noise_array).all() or max_abs > bound + tol:
            _put(f'noise_failure/{index}', noise_array)
            REC['noise_validation_failure'] = {
                'alpha': alpha, 'bound': float(bound), 'max_abs': max_abs,
                'shape': list(noise_array.shape), 'dtype': str(noise_array.dtype),
                'output_shape': list(output.shape), 'output_dtype': str(output.dtype),
                'device': str(output.device), 'module_training': bool(module.training),
                'uniform_bounds': uniform_bounds,
            }
            raise AssertionError(
                f'training hook noise violates alpha/sqrt(seq*hidden) bound: '
                f'max_abs={max_abs}, bound={float(bound)}, shape={list(noise_array.shape)}, '
                f'dtype={noise_array.dtype}, output_shape={list(output.shape)}, '
                f'output_dtype={output.dtype}, device={output.device}')
        if max_abs == 0:
            raise AssertionError('training hook produced all-zero noise')
        REC['noise'].append(noise_array)
        REC['noise_meta'] = REC.get('noise_meta', []) + [
            {'index': index, 'alpha': alpha, 'bound': float(bound),
             'max_abs': max_abs, 'std': float(noise_array.std()),
             'shape': list(noise_array.shape), 'device': str(output.device),
             'uniform_bounds': uniform_bounds}]
        if inputs and hasattr(inputs[0], 'detach'):
            ids = _numpy(inputs[0])
            REC['batches'].append({'input_shape': list(ids.shape),
                                   'input_sha256': hashlib.sha256(ids.tobytes()).hexdigest()})
        return result

    hf_trainer.neftune_post_forward_hook = observed_hook
    # Capture/replay uses the exact function reference Trainer registers.
    from swift.callbacks import TrainerCallback
    from swift.callbacks.mapping import callbacks_map

    class CaptureCallback(TrainerCallback):
        def __init__(self, args, trainer):
            super().__init__(args, trainer)
            self.trainer = trainer
            self.model = None
            self.input_forward = None
            self.forward_calls = 0

        def _trainable(self):
            return [(n, p) for n, p in self.trainer.model.named_parameters() if p.requires_grad]

        def on_train_begin(self, args, state, control, **kwargs):
            # Swift creates callbacks before Transformers attaches `model`
            # to the Trainer instance. Read it at the first lifecycle event.
            self.model = self.trainer.model
            self.input_forward = self.model.forward
            embedding = self.model.get_input_embeddings()
            if float(getattr(embedding, 'neftune_noise_alpha', -1)) != 5.0:
                raise AssertionError('public SFT did not activate NEFTune alpha=5 on input embeddings')
            trainable = self._trainable()
            if not trainable or not any('lora' in n.lower() for n, _ in trainable):
                raise AssertionError('expected trainable LoRA parameters were not injected')
            names = [n for n, _ in trainable]
            REC['trainable_names'] = names
            init_path = os.environ.get('NEFTUNE_INITIAL_ARCHIVE')
            if init_path:
                with np.load(init_path, allow_pickle=False) as z:
                    with torch.no_grad():
                        for i, (name, param) in enumerate(trainable):
                            key = f'initial/{i}'
                            source = torch.from_numpy(np.array(z[key], copy=True)).to(
                                device=param.device, dtype=param.dtype)
                            if list(source.shape) != list(param.shape):
                                raise AssertionError('oracle/candidate LoRA initial shape mismatch: ' + name)
                            param.copy_(source)
            for i, (name, param) in enumerate(trainable):
                _put(f'initial/{i}', param)
                REC['entries'][f'initial-name/{i}'] = name

            def forward_observer(*inputs, **kwargs):
                idx = self.forward_calls
                self.forward_calls += 1
                for key in ('input_ids', 'labels', 'attention_mask', 'position_ids'):
                    if key in kwargs and kwargs[key] is not None:
                        _put(f'batch/{idx}/{key}', kwargs[key])
                return self.input_forward(*inputs, **kwargs)
            self.model.forward = forward_observer
            REC['callback_train_begin'] = {'step': int(state.global_step), 'alpha': 5.0,
                                           'trainable_count': len(trainable)}

        def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None,
                                  lr_scheduler=None, **kwargs):
            step = int(state.global_step) + 1
            grads = 0
            nonzero = 0
            for i, (name, param) in enumerate(self._trainable()):
                key = f'grad/{step}/{i}'
                if param.grad is None:
                    _put(key, None)
                else:
                    _put(key, param.grad)
                    grads += 1
                    if np.any(REC['arrays'][key] != 0):
                        nonzero += 1
            if not grads or not nonzero:
                raise AssertionError(f'no finite nonzero trainable gradient at step {step}')
            REC['steps'].append({'step': step, 'gradient_tensor_count': grads,
                                 'nonzero_gradient_tensor_count': nonzero,
                                 'forward_calls_before_step': self.forward_calls,
                                 'noise_count_before_step': len(REC['noise'])})

        def on_step_end(self, args, state, control, model=None, optimizer=None,
                        lr_scheduler=None, **kwargs):
            step = int(state.global_step)
            for i, (name, param) in enumerate(self._trainable()):
                _put(f'param/{step}/{i}', param)
                optim_state = (optimizer.state.get(param, {}) if optimizer is not None else {})
                for key, value in optim_state.items():
                    _put(f'optim/{step}/{i}/{key}', value)

        def on_log(self, args, state, control, logs=None, **kwargs):
            REC['logs'].append({'step': int(state.global_step),
                                'values': {k: float(v) for k, v in (logs or {}).items()
                                           if isinstance(v, (int, float, np.number))}})

        def on_train_end(self, args, state, control, **kwargs):
            REC['train_end_global_step'] = int(state.global_step)
            self.model.forward = self.input_forward

    callbacks_map['neftune_capture'] = CaptureCallback
    return observed_hook


def _save(state, backend):
    state.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(state / 'measurement.npz', **REC['arrays'],
                        **{f'noise/{i}': x for i, x in enumerate(REC['noise'])})
    REC.pop('arrays')
    REC['noise_count'] = len(REC.pop('noise'))
    REC['noise_meta'] = REC.get('noise_meta', [])
    REC['backend'] = backend
    REC['mode'] = MODE
    REC['state'] = str(state)
    REC['measurement_npz_sha256'] = _hash(state / 'measurement.npz')
    (state / 'measurement.json').write_text(json.dumps(REC, indent=2, sort_keys=True) + '\n')


def worker(args):
    global TORCH, BACKEND, MODE, STATE, ORIGINAL_HOOK
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('Must run inside Slurm allocation on CUDA compute node')
    if not os.path.isdir(args.model):
        raise FileNotFoundError('fixed local Qwen cache missing: ' + args.model)
    if not os.path.isfile(args.dataset):
        raise FileNotFoundError('fixed local training data missing: ' + args.dataset)
    if _hash(args.dataset) != DATASET_SHA256:
        raise ValueError('fixed local dataset bytes changed')
    for filename, digest in MODEL_FILE_HASHES.items():
        path = Path(args.model) / filename
        if not path.is_file() or _hash(path) != digest:
            raise ValueError('fixed Qwen cache file missing or changed: ' + filename)
    backend, mode, state = args.backend, args.mode, args.state.resolve()
    if backend not in ('torch', 'jittor') or mode not in ('capture', 'replay'):
        raise ValueError('invalid backend/mode')
    if backend == 'torch' and mode != 'replay':
        raise ValueError('native Torch run must replay candidate hook noise')
    if backend == 'jittor' and mode != 'capture':
        raise ValueError('Jittor candidate run must capture real hook noise')
    state.mkdir(parents=True, exist_ok=False)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', HF_DEACTIVATE_ASYNC_LOAD='1')
    from _ecosystem_runner import _configure_tf32, _import_torch
    torch = _import_torch(backend)
    _configure_tf32(torch, 'cuda')
    TORCH, BACKEND, MODE, STATE = torch, backend, mode, state
    jt = None
    policy = ExitStack()
    if backend == 'jittor':
        import jittor as jt
        policy.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback='error'))
        if not torch.cuda.is_available():
            raise RuntimeError('candidate CUDA unavailable')
    elif not torch.cuda.is_available():
        raise RuntimeError('native Torch CUDA unavailable')
    if backend == 'jittor':
        from protocol_runtime import framework_identity
        REC['framework_identity'] = framework_identity()
        REC['fallback_start'] = int(jt.core.backend_fallback_count())
    else:
        REC['fallback_start'] = 0
    REC['job'] = os.environ['SLURM_JOB_ID']
    REC['source_commit'] = os.environ.get('CUDA16_SOURCE_COMMIT', '')
    REC['node'] = os.environ['SLURMD_NODENAME']
    REC['gpu_name'] = torch.cuda.get_device_name(0)
    REC['model_path'] = str(Path(args.model).resolve())
    REC['dataset_path'] = str(Path(args.dataset).resolve())
    REC['model_file_sha256'] = _hash(Path(args.model) / 'model.safetensors')
    REC['model_files_sha256'] = {name: _hash(Path(args.model) / name) for name in MODEL_FILE_HASHES}
    REC['dataset_sha256'] = _hash(args.dataset)
    import transformers
    REC['transformers_version'] = transformers.__version__
    REC['swift_version'] = metadata.version('ms-swift')
    REC['swift_direct_url'] = json.loads(metadata.distribution('ms-swift').read_text('direct_url.json') or '{}')
    if REC['swift_version'] != '4.5.2' or UPSTREAM_COMMIT not in REC['swift_direct_url'].get('url', ''):
        raise RuntimeError('installed ms-swift is not the fixed 4.5.2 source')
    if transformers.__version__ != '4.56.2':
        raise RuntimeError('installed transformers differs from the approved CUDA protocol')
    REC['python'] = sys.version
    REC['upstream_commit'] = UPSTREAM_COMMIT
    REC['official_train_sha256'] = OFFICIAL_TRAIN_SHA256
    hf_trainer = importlib.import_module('transformers.trainer')
    trainer_utils = importlib.import_module('transformers.trainer_utils')
    # Trainer imports this function into its module namespace. In shim
    # environments that namespace may have been cleared during package setup;
    # resolve the pinned implementation from trainer_utils and restore the
    # exact function Trainer calls before probing or wrapping it.
    ORIGINAL_HOOK = getattr(hf_trainer, 'neftune_post_forward_hook', None)
    hook_source = 'transformers.trainer'
    if not callable(ORIGINAL_HOOK):
        ORIGINAL_HOOK = getattr(trainer_utils, 'neftune_post_forward_hook', None)
        hook_source = 'transformers.trainer_utils'
    if not callable(ORIGINAL_HOOK):
        raise RuntimeError('Transformers 4.56.2 has no callable NEFTune hook')
    hf_trainer.neftune_post_forward_hook = ORIGINAL_HOOK
    REC['neftune_hook_source'] = hook_source
    REC['noise_probe'] = _native_noise_probe(torch)
    seed = 2026
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    _install_observer(torch, backend, mode, state, args.noise)
    from swift.pipelines import sft_main
    argv = [
        '--model', args.model,
        '--dataset', args.dataset,
        '--tuner_type', 'lora',
        '--torch_dtype', 'float32',
        '--fp16', 'false',
        '--neftune_noise_alpha', '5',
        '--max_steps', '3',
        '--num_train_epochs', '1',
        '--max_length', '64',
        '--per_device_train_batch_size', '1',
        '--gradient_accumulation_steps', '1',
        '--train_dataloader_shuffle', 'false',
        '--dataloader_num_workers', '0',
        '--gradient_checkpointing', 'false',
        '--learning_rate', '1e-4',
        '--optim', 'adamw_torch',
        '--weight_decay', '0',
        '--adam_beta2', '0.95',
        '--max_grad_norm', '0',
        '--lr_scheduler_type', 'constant',
        '--warmup_steps', '0',
        '--lora_rank', '8',
        '--lora_alpha', '32',
        '--lora_dropout', '0',
        '--logging_strategy', 'steps',
        '--logging_steps', '1',
        '--save_strategy', 'steps',
        '--save_steps', '3',
        '--save_total_limit', '1',
        '--report_to', 'none',
        '--seed', str(seed),
        '--data_seed', str(seed),
        '--output_dir', str(state / 'swift-output'),
        '--callbacks', 'neftune_capture',
    ]
    REC['swift_sft_argv'] = ['swift', 'sft', *argv]
    try:
        sft_main(argv)
        if REC.get('train_end_global_step') != 3:
            raise AssertionError('public swift sft did not complete exactly 3 optimizer steps')
        if len(REC['steps']) != 3 or len(REC['noise']) != 3:
            raise AssertionError(f"expected 3 steps and 3 training forwards, got {len(REC['steps'])}/{len(REC['noise'])}")
        if backend == 'jittor' and int(jt.core.backend_fallback_count()) != REC['fallback_start']:
            raise AssertionError('Jittor fallback counter changed during CUDA run')
    except BaseException as exc:
        REC['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        raise
    finally:
        if backend == 'jittor':
            REC['fallback_end'] = int(jt.core.backend_fallback_count())
        policy.close()
        _save(state, backend)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='action', required=True)
    b = sub.add_parser('bound-probe')
    b.add_argument('--model-config', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--sequence-length', type=int, default=39)
    b.add_argument('--alpha', type=float, default=5.0)
    b.add_argument('--seed', type=int, default=2026)
    b.add_argument('--draws', type=int, default=32)
    w = sub.add_parser('worker')
    w.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    w.add_argument('--mode', choices=['capture', 'replay'], required=True)
    w.add_argument('--model', required=True)
    w.add_argument('--dataset', required=True)
    w.add_argument('--state', type=Path, required=True)
    w.add_argument('--noise', default='')
    args = p.parse_args()
    if args.action == 'bound-probe':
        bound_probe(args)
    elif args.action == 'worker':
        worker(args)


if __name__ == '__main__':
    main()
