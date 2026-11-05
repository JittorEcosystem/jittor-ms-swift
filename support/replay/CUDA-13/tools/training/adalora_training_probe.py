"""Measure a real Swift public SFT Trainer AdaLoRA run on one CUDA device.

The subclass only observes Swift's public pipeline and Trainer. It does not
replace AdaLoRA's optimizer, rank allocator, forward, loss, or update logic.
"""

import argparse
from contextlib import ExitStack
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import subprocess
import zipfile

CASE = 'ms_swift_public_trainer_adalora_qwen25_15b'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_inventory(root):
    root = Path(root).resolve()
    return {p.relative_to(root).as_posix(): digest(p)
            for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--initial-state', type=Path,
                   help='Native reference NPZ for the exact same seed; candidate only')
    p.add_argument('--upstream', type=Path, required=True)
    p.add_argument('--wheel', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--runtime', choices=('torch', 'jittor'), required=True)
    p.add_argument('--device', choices=('cuda',), default='cuda')
    p.add_argument('--seed', type=int, choices=(0, 7, 19), required=True)
    a = p.parse_args(argv)
    a.root, a.model, a.dataset, a.upstream = (x.resolve() for x in
        (a.root, a.model, a.dataset, a.upstream))
    a.wheel, a.output = a.wheel.resolve(), a.output.resolve()
    if a.initial_state is not None:
        a.initial_state = a.initial_state.resolve()
        if a.root in a.initial_state.parents:
            p.error('Reference state must be outside the source checkout')
    if a.runtime == 'torch' and a.initial_state is not None:
        p.error('Only the candidate may consume the native initial-state anchor')
    if a.runtime == 'jittor' and a.initial_state is None:
        p.error('Candidate requires the same-seed native initial-state anchor')
    if a.root in a.output.parents or a.output == a.root:
        p.error('All measurements must be written outside the source checkout')
    if a.root in a.model.parents or a.root in a.dataset.parents:
        p.error('Model and fixed dataset must be outside the source checkout')
    if not a.model.is_dir() or not a.dataset.is_file() or not a.wheel.is_file():
        p.error('Missing local model, dataset, or actual installed Swift wheel')
    if a.output.exists():
        p.error('Refusing to overwrite an existing measurement')
    return a


def run(a):
    import numpy as np
    from component_measure import installed_distribution
    from registry_inventory import inventory
    import _ecosystem_runner as runtime

    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', MODELSCOPE_OFFLINE='1',
                      HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      USE_TF='0', USE_FLAX='0', JITTOR_ECOSYSTEM_TF32='0')
    sys.path.insert(0, str(a.root / 'tools/training'))
    arrays, observed_devices, failures, grad_masks = {}, {}, [], {}
    identities, step_state = {}, {'forwards': 0, 'gradient_steps': 0, 'updates': 0}
    model_files = file_inventory(a.model)
    dataset_sha = digest(a.dataset)
    initial_state = None
    if a.initial_state is not None:
        with np.load(a.initial_state, allow_pickle=False) as archive:
            initial_state = {name[len('initial/parameter/'):]: np.array(archive[name], copy=True)
                             for name in archive.files if name.startswith('initial/parameter/')}
        if not initial_state:
            raise ValueError('Native reference contains no adapter initial-state tensors')
    initial_state_sha = digest(a.initial_state) if a.initial_state is not None else None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    work = a.output.with_name(a.output.stem + '.work')
    work.mkdir(exist_ok=False)

    with ExitStack() as stack:
        torch = runtime._import_torch(a.runtime)
        jt = sys.modules.get('jittor') if a.runtime == 'jittor' else None
        if a.runtime == 'jittor':
            import jittor as jt
            from protocol_runtime import framework_identity
            framework = framework_identity()
            fallback_before = int(jt.core.backend_fallback_count())
        else:
            framework, fallback_before = None, None
        runtime._select_device(torch, a.runtime, a.device, policy_stack=stack)
        if jt is not None:
            stack.enter_context(jt.runtime.scope(backend_fallback='error'))
        precision = runtime._configure_tf32(torch, a.device)
        torch.set_num_threads(1)
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        if not torch.cuda.is_available():
            raise RuntimeError('Requested CUDA but the selected runtime reports no CUDA device')

        swift_source = inventory('ms-swift', a.upstream)
        import swift
        distribution = installed_distribution(swift_source, swift)
        with zipfile.ZipFile(a.wheel) as wheel:
            names = wheel.namelist()
            if len(names) != len(set(names)):
                raise ValueError('Actual Swift wheel contains duplicate members')
            payload = {name[len('swift/'):]: hashlib.sha256(wheel.read(name)).hexdigest()
                       for name in names if name.startswith('swift/') and not name.endswith('/')}
            metadata_names = [name for name in names if name.endswith('.dist-info/METADATA')]
            if len(metadata_names) != 1:
                raise ValueError('Expected one actual ms-swift wheel metadata record')
            header = BytesParser().parsebytes(wheel.read(metadata_names[0]))
            if ((header.get('Name') or '').replace('_', '-').lower() != 'ms-swift'
                    or header.get('Version') != distribution.get('version')):
                raise ValueError('Actual Swift wheel identity differs from installed distribution')
        if payload != distribution.get('installed_files_sha256'):
            raise ValueError('Installed Swift payload differs from the actual wheel')
        for relative, expected in payload.items():
            source_path = a.upstream / 'swift' / relative
            if not source_path.is_file() or digest(source_path) != expected:
                raise ValueError('Installed Swift wheel differs from pinned source: ' + relative)
        distribution['wheel_sha256'] = digest(a.wheel)
        distribution['payload_source_sha256'] = {'swift/' + name: value for name, value in payload.items()}
        from swift.arguments import SftArguments
        from swift.pipelines.train.sft import SwiftSft
        from swift.trainers import TrainerFactory
        from transformers import TrainerCallback

        class Observer(TrainerCallback):
            def __init__(self, model):
                self.model = model
                self.parameters = dict(model.named_parameters())
                self.trainable = {n: p for n, p in self.parameters.items() if p.requires_grad}
                self.frozen = [n for n, p in self.parameters.items() if not p.requires_grad]
                self.buffers = dict(model.named_buffers())
                self.outputs = []
                self.embeddings = []
                if not self.trainable or any('lora_' not in n.lower() for n in self.trainable):
                    failures.append('AdaLoRA did not expose only adapter trainable parameters')
                if initial_state is not None:
                    if set(initial_state) != set(self.trainable):
                        failures.append('Native initial state does not match candidate trainable parameter names')
                    with torch.no_grad():
                        for name, parameter in self.trainable.items():
                            source = initial_state.get(name)
                            if source is None or tuple(source.shape) != tuple(parameter.shape):
                                failures.append('Native initial-state tensor differs in name/shape: ' + name)
                                continue
                            source_tensor = torch.from_numpy(source.copy()).to(parameter.device)
                            parameter.copy_(source_tensor)
                for name, parameter in self.parameters.items():
                    if parameter.device.type != 'cuda':
                        failures.append('Parameter is not on CUDA: ' + name)
                    if a.runtime == 'jittor' and parameter.location() != 'device':
                        failures.append('Parameter is not physically resident on CUDA: ' + name)
                    if parameter.requires_grad:
                        self.capture('initial/parameter/' + name, parameter)
                self.hooks = [model.register_forward_hook(self.observe_forward, with_kwargs=True)]

            def capture(self, name, value):
                if value is None:
                    return None
                if value.device.type != 'cuda':
                    failures.append('Observed tensor is not on CUDA: ' + name)
                if a.runtime == 'jittor':
                    value.sync()
                    if value.location() != 'device' or jt.core.dispatch_context([value])[0] != 'cuda':
                        failures.append('Tensor failed CUDA residency/dispatch check: ' + name)
                observed_devices[name] = str(value.device)
                data = np.array(value.detach().cpu().numpy(), copy=True)
                if data.dtype.kind == 'f' and not np.isfinite(data).all():
                    failures.append('Non-finite tensor: ' + name)
                arrays[name] = data
                return data

            def observe_forward(self, module, inputs, kwargs, output):
                step = step_state['forwards']
                prefix = f'step/{step}/'
                if inputs:
                    failures.append('Unexpected positional inputs at Swift model boundary')
                for name in ('input_ids', 'attention_mask', 'labels'):
                    value = kwargs.get(name)
                    if value is None:
                        failures.append('Missing actual model input: ' + name)
                    else:
                        self.capture(prefix + 'input/' + name, value)
                loss = getattr(output, 'loss', None)
                logits = getattr(output, 'logits', None)
                if loss is None or logits is None:
                    failures.append('The actual Swift SFT forward omitted loss or logits')
                self.capture(prefix + 'output/loss', loss)
                self.capture(prefix + 'output/logits', logits)
                step_state['forwards'] += 1
                self.outputs.append(step)

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                step = step_state['gradient_steps']
                if int(state.global_step) != step or self.outputs != [step]:
                    failures.append('Unexpected Swift forward/gradient/update order')
                for name, parameter in self.trainable.items():
                    grad_masks[f'step/{step}/gradient/{name}'] = parameter.grad is None
                    if parameter.grad is not None:
                        self.capture(f'step/{step}/gradient/{name}', parameter.grad)
                self.capture_rank_pattern(step, f'step/{step}/rank/pre_update')
                step_state['gradient_steps'] += 1

            def on_step_end(self, args, state, control, **kwargs):
                step = step_state['updates']
                if int(state.global_step) != step + 1 or self.outputs != [step]:
                    failures.append('Unexpected Swift optimizer update order')
                for name, parameter in self.trainable.items():
                    self.capture(f'step/{step}/parameter/post_update/{name}', parameter)
                self.capture_rank_pattern(step, f'step/{step}/rank/post_update')
                self.outputs.clear()
                step_state['updates'] += 1
                print('ADALORA_UPDATE_COMPLETE runtime=%s seed=%d step=%d' %
                      (a.runtime, a.seed, step + 1), flush=True)

            def capture_rank_pattern(self, step, prefix):
                configs = getattr(self.model, 'peft_config', {})
                config = configs.get('default') if isinstance(configs, dict) else None
                pattern = getattr(config, 'rank_pattern', None)
                if not pattern:
                    # PEFT does not create rank_pattern until the first call to
                    # model.zero_grad after optimizer.step. At step 0's
                    # pre-optimizer hook the exact allocation is still the
                    # configured full init_r for every lora_E vector.
                    allocator = getattr(self.model, 'rankallocator', None)
                    if step != 0 or not prefix.endswith('/pre_update') or allocator is None:
                        failures.append('AdaLoRA rank_pattern is missing at step %d' % step)
                        return
                    budget, masked = allocator.budget_schedule(0)
                    if budget != allocator.init_bgt or masked:
                        failures.append('AdaLoRA step-zero rank schedule is not the full init rank')
                        return
                    pattern = {name.removeprefix('base_model.model.'):
                               np.ones((parameter.shape[0],), dtype=np.bool_)
                               for name, parameter in self.trainable.items() if 'lora_E' in name}
                    if len(pattern) != len(self.trainable) // 3:
                        failures.append('Could not derive every initial AdaLoRA rank mask')
                        return
                for name, mask in sorted(pattern.items()):
                    if hasattr(mask, 'detach'):
                        value = mask.detach().cpu().numpy()
                    else:
                        value = np.asarray(mask)
                    arrays[prefix + '/' + name] = np.array(value, copy=True)

        class ObservedSft(SwiftSft):
            def train(self, trainer):
                qualified = type(trainer).__module__ + '.' + type(trainer).__name__
                selected = TrainerFactory.TRAINER_MAPPING[self.args.task_type]
                if type(trainer) is not TrainerFactory.get_trainer_cls(self.args):
                    failures.append('Swift selected a different registered Trainer class')
                identities.update(model_family=trainer.model.model_meta.model_type,
                    task=trainer.model.model_info.task_type, trainer=self.args.task_type,
                    trainer_class=qualified, trainer_registry_target=selected,
                    model_class=type(trainer.model).__module__ + '.' + type(trainer.model).__name__,
                    template_type=trainer.template.template_meta.template_type)
                observer = Observer(trainer.model)
                trainer.add_callback(observer)
                try:
                    result = super().train(trainer)
                finally:
                    for handle in observer.hooks:
                        handle.remove()
                identities.update(trainable_parameters=sorted(observer.trainable),
                    frozen_parameters=sorted(observer.frozen), buffer_names=sorted(observer.buffers))
                return result

        args = SftArguments(model=str(a.model), model_type='qwen2', template='qwen',
            dataset=[str(a.dataset)],
            split_dataset_ratio=0., use_hf=True, output_dir=str(work / 'trainer'),
            add_version=False, tuner_type='adalora', torch_dtype='float32', device_map='cuda:0',
            use_cpu=False, bf16=False, fp16=False, per_device_train_batch_size=1,
            gradient_accumulation_steps=1, max_steps=3, max_length=64,
            learning_rate=1e-4, weight_decay=0., optim='adamw_torch',
            lr_scheduler_type='constant', warmup_steps=0, max_grad_norm=0.,
            gradient_checkpointing=False, dataset_shuffle=False, train_dataloader_shuffle=False,
            dataloader_num_workers=0, dataloader_pin_memory=False, dataset_num_proc=1,
            logging_steps=1, disable_tqdm=True, report_to=[], save_strategy='no',
            eval_strategy='no', check_model=False,
            use_logits_to_keep=False, tf32=False, seed=a.seed, data_seed=a.seed,
            target_modules=['q_proj', 'v_proj'], adalora_init_r=4, adalora_target_r=2,
            adalora_tinit=0, adalora_tfinal=1, adalora_deltaT=1,
            adalora_beta1=.85, adalora_beta2=.85, adalora_orth_reg_weight=.5,
            lora_alpha=4, lora_dropout=0.)
        observed = ObservedSft(args).main()
        runtime._synchronize(torch, a.runtime, a.device)

        fallback_after = int(jt.core.backend_fallback_count()) if jt is not None else None
        if fallback_after != fallback_before:
            failures.append('Backend fallback counter changed')
        if step_state != {'forwards': 3, 'gradient_steps': 3, 'updates': 3}:
            failures.append('Expected exactly three real Swift optimizer updates: ' + repr(step_state))
        if len(identities.get('trainable_parameters', [])) == 0:
            failures.append('No trainable AdaLoRA parameters were measured')

    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('xb') as stream:
        np.savez(stream, **arrays)
    binary = getattr(getattr(torch, '_C', None), '__file__', None) if a.runtime == 'torch' else None
    runtime_identity = {'python': sys.version, 'python_executable': sys.executable,
        'torch_version': str(torch.__version__), 'torch_module': str(getattr(torch, '__file__', '')),
        'torch_binary_extension': binary,
        'torch_binary_sha256': digest(binary) if binary and Path(binary).is_file() else None}
    metadata = {'case': CASE, 'runtime': a.runtime, 'device': a.device, 'seed': a.seed,
        'status': 'passed' if not failures else 'failed', 'failures': failures,
        'steps': step_state, 'gradient_none_masks': grad_masks, 'identity': identities,
        'model': str(a.model), 'model_files_sha256': model_files,
        'dataset': str(a.dataset), 'dataset_sha256': dataset_sha,
        'initial_state': str(a.initial_state) if a.initial_state else None,
        'initial_state_sha256': initial_state_sha,
        'upstream': swift_source['upstream'], 'upstream_source_sha256': swift_source,
        'swift_distribution': distribution, 'runtime_identity': runtime_identity,
        'precision': precision, 'fallback_before': fallback_before,
        'fallback_after': fallback_after, 'framework_identity': framework,
        'observed_tensor_devices': observed_devices,
        'hardware': {'cuda_device_name': torch.cuda.get_device_name(0),
            'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES', ''),
            'slurm_job_id': os.environ.get('SLURM_JOB_ID', ''),
            'nvidia_smi': subprocess.run(['nvidia-smi', '--query-gpu=name,uuid,driver_version,memory.total',
                '--format=csv,noheader'], capture_output=True, text=True, check=False).stdout.strip()},
        'configuration': {'tuner_type': 'adalora', 'torch_dtype': 'float32', 'target_modules': ['q_proj','v_proj'],
            'init_r': 4, 'target_r': 2, 'total_steps': 3, 'tinit': 0, 'tfinal': 1,
            'deltaT': 1, 'alpha': 4, 'dropout': 0., 'learning_rate': 1e-4,
            'optimizer': 'adamw_torch', 'batch_size': 1, 'gradient_accumulation_steps': 1,
            'max_length': 64, 'tf32': False},
        'rank_allocation_observation': 'step-zero pre-update uses PEFT init_bgt full-rank mask before the first model.zero_grad allocation; later masks are PEFT AdaLoraConfig.rank_pattern captured after model.zero_grad and on_step_end.',
        'measurement_command': [sys.executable, *sys.argv],
        'measurement_source_sha256': {str(p.relative_to(a.root)): digest(p) for p in
            (Path(__file__).resolve(), a.root/'tools/training/_ecosystem_runner.py',
             a.root/'tools/training/run_adalora_cuda.py',
             a.root/'tools/training/component_measure.py', a.root/'tools/training/registry_inventory.py',
             a.root/'tools/training/protocol_runtime.py', a.root/'support/training-protocol.json')}}
    report = a.output.with_suffix('.json')
    with report.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print('ADALORA_RESULT ' + json.dumps(metadata, ensure_ascii=False))
    if failures:
        raise RuntimeError('AdaLoRA evidence gate failed; raw output and metadata preserved: ' + str(report))


def main(argv=None):
    a = parse_args(argv)
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise RuntimeError('Model and dataset execution must be explicitly offline')
    run(a)


if __name__ == '__main__':
    main()
