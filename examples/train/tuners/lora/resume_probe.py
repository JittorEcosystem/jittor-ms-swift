"""CUDA-only, public Swift Trainer LoRA checkpoint continuation measurement.

Run each action in a fresh process on a Slurm CUDA compute node. This is a
representative configuration, not the fixed FULL SFT support protocol.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import random
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT / 'tools/training'), str(ROOT / 'tools')]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['prepare', 'continuous', 'split', 'resume'])
    p.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    p.add_argument('--state', type=Path, required=True)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or not os.environ.get('SLURMD_NODENAME'):
        raise RuntimeError('Must run on an allocated Slurm compute node')
    state = a.state.resolve()
    if state == ROOT or ROOT in state.parents:
        raise ValueError('Evidence must be outside the checkout')
    state.mkdir(parents=True, exist_ok=True)
    import numpy as np
    from _ecosystem_runner import _import_torch, _configure_tf32
    from upstream_inventory import verify_installed
    from protocol_runtime import framework_identity, validate_framework_identity
    torch = _import_torch(a.backend)
    model_dir = state / 'model'
    with ExitStack() as stack:
        jt = None
        if a.backend == 'jittor':
            import jittor as jt
            stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback='error'))
            frameworks = framework_identity()
            fallback = int(jt.core.backend_fallback_count())
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable')
        _configure_tf32(torch, 'cuda')
        if a.action == 'prepare':
            if a.backend != 'torch':
                raise ValueError('Use independent native Torch to prepare shared artifacts')
            # Reuse the established initial checkpoint/tokenizer constructor.
            # Host checkpoint construction occurs only inside the CUDA allocation;
            # it is not a CPU backend acceptance result.
            from swift_training_probe import prepare
            from types import SimpleNamespace
            prepare(torch, SimpleNamespace(model=model_dir))
            rows = [{'messages': [{'role': 'user', 'content': f'word{i} word3 word7'},
                                  {'role': 'assistant', 'content': f'word{i+1} word8 word9'}]}
                    for i in range(6)]
            (state / 'train.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
            return
        import swift
        from swift.arguments import SftArguments
        from swift.pipelines.train.sft import SwiftSft
        from swift.trainers import TrainerFactory
        from transformers import TrainerCallback
        config = json.loads((ROOT / 'compatibility.json').read_text())
        recipe = {n: metadata.version(n) for n in config['recipe_versions']}
        if recipe != config['recipe_versions']:
            raise ValueError('Companion recipe changed')
        source = verify_installed(Path(swift.__file__).resolve().parent)
        if subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True).strip():
            raise ValueError('Measurement source checkout must be clean')
        arrays, trace = {}, []
        destination = state / a.backend / a.action
        destination.mkdir(parents=True, exist_ok=False)
        identity = dict(backend=a.backend, action=a.action, pid=os.getpid(),
                        job=os.environ['SLURM_JOB_ID'], node=os.environ['SLURMD_NODENAME'],
                        commit=subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip(),
                        recipe_versions=recipe, upstream_source_sha256=source,
                        hardware=torch.cuda.get_device_name(), model_files={
                            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                            for f in model_dir.iterdir() if f.is_file()})

        def encode(value, key):
            if torch.is_tensor(value):
                if jt and value.device.type == 'cuda':
                    value.sync()
                    if value.location() != 'device':
                        raise AssertionError('CUDA tensor lacks physical device residency: ' + key)
                data = np.array(value.detach().cpu().numpy(), copy=True)
                if data.dtype.kind in 'fc' and not np.isfinite(data).all():
                    raise AssertionError('Nonfinite tensor: ' + key)
                arrays[key] = data
                return {'array': key, 'dtype': str(data.dtype), 'shape': list(data.shape)}
            if isinstance(value, np.ndarray):
                arrays[key] = value.copy()
                return {'array': key, 'dtype': str(value.dtype), 'shape': list(value.shape)}
            if isinstance(value, dict):
                return {str(k): encode(v, key + '/' + str(k)) for k, v in value.items()}
            if isinstance(value, (tuple, list)):
                return [encode(v, key + '/' + str(i)) for i, v in enumerate(value)]
            if isinstance(value, np.generic):
                return value.item()
            if value is None or isinstance(value, (str, int, float, bool)):
                return value
            raise TypeError('Unmeasured state type: ' + str(type(value)))

        def rng():
            return dict(python=random.getstate(), numpy=np.random.get_state(),
                        cpu=torch.random.get_rng_state(), cuda=torch.cuda.random.get_rng_state())

        class Observer(TrainerCallback):
            def __init__(self, trainer):
                self.trainer = trainer
                self.model = trainer.model
                self.step = 0
                self.forward_count = 0
                self.parameters = dict(self.model.named_parameters())
                self.trainable = {n: v for n, v in self.parameters.items() if v.requires_grad}
                if len(self.trainable) != 4 or any(v.dtype != torch.float32 for v in self.parameters.values()):
                    raise AssertionError('Expected four FP32 LoRA q/v A/B parameters')
                identity['trainable'] = sorted(self.trainable)
                identity['frozen'] = sorted(set(self.parameters) - set(self.trainable))
                def before(module, inputs, kwargs):
                    self.forward_count += 1
                    key = f'pre/{self.trainer.state.global_step + 1}'
                    trace.append(dict(event='forward', step=self.trainer.state.global_step + 1,
                                      rng=encode(rng(), key + '/rng'),
                                      parameters=encode(self.parameters, key + '/parameters'),
                                      optimizer=encode(self.trainer.optimizer.state_dict(), key + '/optimizer'),
                                      scheduler=encode(self.trainer.lr_scheduler.state_dict(), key + '/scheduler'),
                                      inputs=encode(kwargs, key + '/inputs')))
                self.hook = self.model.register_forward_pre_hook(before, with_kwargs=True)
                def after(module, inputs, output):
                    key = f'output/{self.trainer.state.global_step + 1}'
                    trace.append(dict(event='output', step=self.trainer.state.global_step + 1,
                                      loss=encode(output.loss, key + '/loss'),
                                      logits=encode(output.logits, key + '/logits')))
                self.output_hook = self.model.register_forward_hook(after)

            def on_train_begin(self, args, state, control, **kwargs):
                if a.action == 'resume':
                    # Trainer restores saved RNG after this public callback and
                    # before the first resumed forward. Disturb every stream so
                    # equality cannot pass merely because the seeds match and
                    # this dropout-free model consumes no training randomness.
                    before_rng = rng()
                    for _ in range(11):
                        random.random()
                        np.random.random()
                    # Force evaluation as Jittor random operations are lazy.
                    torch.rand(11, device='cpu').sum().item()
                    torch.rand(11, device='cuda').sum().item()
                    after_rng = rng()
                    changed = dict(python=before_rng['python'] != after_rng['python'],
                        numpy=(before_rng['numpy'][2] != after_rng['numpy'][2]
                               or not np.array_equal(before_rng['numpy'][1], after_rng['numpy'][1])),
                        **{name: not np.array_equal(before_rng[name].cpu().numpy(),
                                                    after_rng[name].cpu().numpy())
                           for name in ['cpu', 'cuda']})
                    if not all(changed.values()):
                        raise AssertionError('RNG perturbation did not affect all four streams')
                    identity['resume_rng_perturbation'] = changed
                    identity['resume_rng_disturbed_before_public_restore'] = True

            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                prefix = f'grad/{state.global_step + 1}'
                gradients = {}
                for name, value in self.parameters.items():
                    if value.device.type != 'cuda':
                        raise AssertionError('Model parameter is not CUDA: ' + name)
                    if value.requires_grad and value.grad is None:
                        raise AssertionError('Missing trainable gradient: ' + name)
                    gradients[name] = encode(value.grad, prefix + '/' + name)
                trace.append(dict(event='gradients', step=state.global_step + 1, values=gradients))

            def on_step_end(self, args, state, control, **kwargs):
                self.step = int(state.global_step)
                trace.append(dict(event='update', step=self.step,
                    parameters=encode(self.parameters, f'update/{self.step}/parameters'),
                    optimizer=encode(self.trainer.optimizer.state_dict(), f'update/{self.step}/optimizer'),
                    scheduler=encode(self.trainer.lr_scheduler.state_dict(), f'update/{self.step}/scheduler')))
                (state_root / (a.backend + '-warmup.done')).write_text(str(os.getpid()))
                if a.action == 'split' and state.global_step == 2:
                    control.should_training_stop = True

        class ObservedSft(SwiftSft):
            def train(self, trainer):
                if type(trainer) is not TrainerFactory.get_trainer_cls(self.args):
                    raise AssertionError('Unexpected Trainer class')
                identity['trainer'] = type(trainer).__module__ + '.' + type(trainer).__name__
                # Explicit, identical initial LoRA state; the public Trainer owns
                # all subsequent loading, backward, updates, saving and restoring.
                if a.action != 'resume':
                    fixture = state_root / 'adapter-initial.npz'
                    params = {n: v for n, v in trainer.model.named_parameters() if v.requires_grad}
                    if not fixture.exists():
                        if a.backend != 'torch':
                            raise ValueError('Independent oracle must bind initial adapters first')
                        gen = np.random.RandomState(23)
                        np.savez(fixture, **{n: np.zeros(tuple(v.shape), dtype=np.float32)
                            if 'lora_B' in n else gen.normal(0, .02, tuple(v.shape)).astype(np.float32)
                            for n, v in params.items()})
                    with np.load(fixture) as initial, torch.no_grad():
                        if set(initial.files) != set(params):
                            raise AssertionError('Adapter parameter inventory changed')
                        for n, v in params.items():
                            v.copy_(torch.tensor(initial[n], device='cuda'))
                observer = Observer(trainer)
                trainer.add_callback(observer)
                try:
                    result = super().train(trainer)
                finally:
                    observer.hook.remove()
                    observer.output_hook.remove()
                expected = 2 if a.action == 'split' else 3
                if trainer.state.global_step != expected or observer.forward_count != (1 if a.action == 'resume' else expected):
                    raise AssertionError('Wrong update count or resumed data cursor')
                identity['final_step'] = int(trainer.state.global_step)
                identity['log_history'] = trainer.state.log_history
                return result

        state_root = state
        checkpoint = state / a.backend / 'split/trainer/checkpoint-2'
        args = SftArguments(model=str(model_dir), model_type='llama', template='llama',
            dataset=[str(state / 'train.jsonl')], split_dataset_ratio=0., use_hf=True,
            output_dir=str(destination / 'trainer'), add_version=False, tuner_type='lora',
            target_modules=['q_proj', 'v_proj'], lora_rank=4, lora_alpha=8, lora_dropout=0.,
            torch_dtype='float32', use_cpu=False, bf16=False, fp16=False,
            per_device_train_batch_size=1, gradient_accumulation_steps=1, max_steps=3,
            max_length=128, learning_rate=.001, weight_decay=0., optim='adamw_torch',
            lr_scheduler_type='linear', warmup_steps=0, max_grad_norm=0.,
            gradient_checkpointing=False, dataset_shuffle=False, train_dataloader_shuffle=False,
            dataloader_num_workers=0, dataloader_pin_memory=False, dataset_num_proc=1,
            logging_steps=1, disable_tqdm=True, report_to=[], save_strategy='steps', save_steps=1,
            save_only_model=False, eval_strategy='no', check_model=False, use_logits_to_keep=False,
            tf32=False, seed=0, data_seed=0,
            **({'resume_from_checkpoint': str(checkpoint)} if a.action == 'resume' else {}))
        ObservedSft(args).main()
        if jt:
            jt.sync_all()
            identity['framework_identity'] = frameworks
            identity['fallback_delta'] = int(jt.core.backend_fallback_count()) - fallback
            if identity['fallback_delta']:
                raise AssertionError('Backend fallback occurred')
            validate_framework_identity(frameworks, config['framework_source_commit'])
        else:
            torch.cuda.synchronize()
            identity['torch_extension'] = str(torch._C.__file__)
        if verify_installed(Path(swift.__file__).resolve().parent) != source:
            raise ValueError('Installed Swift changed')
        np.savez(destination / 'measurement.npz', **arrays)
        (destination / 'measurement.json').write_text(json.dumps(dict(identity=identity, trace=trace), indent=2) + '\n')
        print('LORA_RESUME_RESULT ' + json.dumps(dict(action=a.action, backend=a.backend, final_step=identity['final_step'])))


if __name__ == '__main__':
    main()
