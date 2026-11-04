"""Capture one real CUDA ``swift sft`` LISA run without changing Swift sources.

Run as separate native-Torch and Jittor-shim processes. The audit observer is
installed at SwiftSft.train; Swift CLI owns model/data loading, loss, backward,
optimizer, scheduler and callback order. Large numeric arrays are written per
step so an external comparator can check every requested value.
"""
import argparse
from contextlib import ExitStack
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(array):
    import numpy as np
    value = np.ascontiguousarray(array)
    return hashlib.sha256(value.view(np.uint8)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', choices=('torch', 'jittor'), required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, choices=(1, 2, 3), default=3)
    parser.add_argument('--capture-layer-outputs', action='store_true')
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.dataset = args.dataset.resolve()
    args.output = args.output.resolve()
    if not args.model.is_dir() or not args.dataset.is_file():
        parser.error('Model cache and fixed local JSONL dataset must already exist')
    if args.output.exists():
        parser.error('Output directory must be new: ' + str(args.output))
    args.output.mkdir(parents=True)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      MODELSCOPE_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false', WANDB_DISABLED='true')

    with ExitStack() as stack:
        jt = None
        if args.runtime == 'jittor':
            os.environ['JITTOR_TORCH_SHIM'] = '1'
            import jittor as jt
            from jittor._runtime.fallback import forbid_backend_fallbacks
            stack.enter_context(jt.runtime.scope(use_cuda=1, backend_fallback='error'))
            stack.enter_context(forbid_backend_fallbacks())
            fallback_before = int(jt.core.backend_fallback_count())
            formal_tools = Path(
                '/home/xinshen/projects/jittor-ms-swift-cuda-20261102/formal-downstream/tools/training')
            if formal_tools.is_dir():
                sys.path.insert(0, str(formal_tools))
                from protocol_runtime import framework_identity, validate_framework_identity
                framework_receipts = framework_identity()
            else:
                raise RuntimeError('Formal downstream receipt verifier is missing')
        else:
            fallback_before = None
            framework_receipts = None

        import numpy as np
        import torch
        is_shim = hasattr(torch, '_torch_compat_install_context')
        if is_shim != (args.runtime == 'jittor'):
            raise RuntimeError('Requested runtime does not own imported torch.Tensor')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in the Slurm worker')
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if jt is not None:
            jt.set_global_seed(args.seed)

        from swift.callbacks import lisa as lisa_module
        from swift.trainers import mixin as trainer_mixin
        from swift.pipelines.train.sft import SwiftSft
        from transformers import TrainerCallback

        # Keep the upstream LISA callback implementation, but feed it the same
        # deterministic 2-layer schedule in both isolated runtimes.
        choices = [(0, 1), (2, 3), (4, 5), (6, 7)]
        original_numpy = lisa_module.np
        original_choice = np.random.choice
        choice_state = {'index': 0}

        class RandomProxy:
            @staticmethod
            def choice(values, size=None, replace=True, p=None):
                if (size == 2 and replace is False and len(values) == 24
                        and choice_state['index'] < len(choices)):
                    result = choices[choice_state['index']]
                    choice_state['index'] += 1
                    return np.asarray(result, dtype=np.int64)
                return original_choice(values, size=size, replace=replace, p=p)

        class NumpyProxy:
            random = RandomProxy()

            def __getattr__(self, name):
                return getattr(np, name)

        lisa_module.np = NumpyProxy()
        # Pinned ms-swift constructs callbacks while Transformers is still
        # initializing Seq2SeqTrainer, before trainer.model is assigned. The
        # official LISACallback constructor dereferences trainer.model there.
        # Defer only that callback instance until SwiftSft.train receives the
        # fully constructed public Trainer; its implementation and event order
        # remain the pinned upstream class.
        lisa_callback_type = trainer_mixin.callbacks_map['lisa']

        class DeferredLISACallback(TrainerCallback):
            def __init__(self, args, trainer):
                self.args = args
                self.trainer = trainer

        trainer_mixin.callbacks_map['lisa'] = DeferredLISACallback
        arrays_by_step = {}
        layer_outputs_by_step = {}
        capture_step = {'value': None}
        trainer_ref = {}
        metadata = {'active_layers': {}, 'inactive_layer_unchanged': {},
                    'layer_update_counts': {}, 'initial_parameter_sha256': {},
                    'input_sha256': {}, 'optimizer_membership': {},
                    'trainable_parameter_names': [], 'losses': {}}

        def tensor_array(value, key, allow_cpu_scalar=False):
            if jt is not None and isinstance(value, jt.Var):
                value = torch.as_tensor(value)
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            if (value.numel() and value.device.type != 'cuda'
                    and not (allow_cpu_scalar and value.numel() == 1)):
                raise AssertionError('Non-CUDA tensor in numeric trace: ' + key)
            result = np.array(value.detach().float().cpu().numpy(), copy=True)
            if not np.isfinite(result).all():
                raise AssertionError('Non-finite tensor in numeric trace: ' + key)
            return result

        def model_parameter_hashes(model):
            result = {}
            for name, param in model.named_parameters():
                if param.device.type != 'cuda':
                    raise AssertionError('Model parameter is not CUDA: ' + name)
                result[name] = sha256_array(tensor_array(param, 'param/' + name))
            return result

        class Audit(TrainerCallback):
            def __init__(self):
                self.model = None
                self.lisa = None
                self.layer_names = {}
                self.before_layer_hashes = {}
                self.pre_optimizer_fields = {}

            def on_train_begin(self, training_args, state, control, model=None, **kwargs):
                self.model = model if model is not None else trainer_ref['trainer'].model
                handler = trainer_ref['trainer'].callback_handler
                callbacks = handler.callbacks
                deferred = [(index, callback) for index, callback in enumerate(callbacks)
                            if isinstance(callback, DeferredLISACallback)]
                if len(deferred) != 1:
                    raise AssertionError('Expected exactly one deferred LISA callback')
                index, _ = deferred[0]
                self.lisa = lisa_callback_type(training_args, trainer_ref['trainer'])
                callbacks[index] = self.lisa
                matches = [cb for cb in callbacks if type(cb).__name__ == 'LISACallback']
                if len(matches) != 1:
                    raise AssertionError('Expected exactly one public LISACallback')
                if matches[0] is not self.lisa:
                    raise AssertionError('Installed LISA callback instance changed')
                if (self.lisa.n_layers, self.lisa.step_interval,
                        self.lisa.total_layers) != (2, 1, 24):
                    raise AssertionError('Unexpected LISA config/layer inventory')
                for name, param in self.model.named_parameters():
                    if param.device.type != 'cuda':
                        raise AssertionError('Parameter is not CUDA: ' + name)
                all_hashes = model_parameter_hashes(self.model)
                metadata['initial_parameter_sha256'] = all_hashes
                metadata['trainable_parameter_names'] = [
                    name for name, param in self.model.named_parameters() if param.requires_grad]
                if args.capture_layer_outputs:
                    capture_modules = [('embed_tokens', self.model.get_submodule('model.embed_tokens'))]
                    capture_modules.extend(
                        ('layer.%02d' % index, layer)
                        for index, layer in enumerate(
                            self.model.get_submodule(self.lisa.layers_attribute)))
                    layer0 = self.model.get_submodule(self.lisa.layers_attribute)[0]
                    for module_name in (
                            'input_layernorm', 'self_attn', 'self_attn.q_proj',
                            'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                            'post_attention_layernorm', 'mlp', 'mlp.gate_proj',
                            'mlp.up_proj', 'mlp.act_fn', 'mlp.down_proj'):
                        capture_modules.append((
                            'layer.00.' + module_name, layer0.get_submodule(module_name)))
                    capture_modules.extend((
                        ('norm', self.model.get_submodule('model.norm')),
                        ('lm_head', self.model.get_submodule('lm_head'))))

                    def capture_output(name):
                        def hook(module, inputs, output):
                            step = capture_step['value']
                            if step is None:
                                return
                            value = output[0] if isinstance(output, (tuple, list)) else output
                            layer_outputs_by_step.setdefault(step, {})[name + '/output'] = \
                                tensor_array(value, 'activation/' + name + '/output')
                            if name.startswith('layer.') and inputs:
                                hidden = inputs[0]
                                layer_outputs_by_step[step][name + '/input'] = \
                                    tensor_array(hidden, 'activation/' + name + '/input')
                        return hook

                    for module_name, module in capture_modules:
                        module.register_forward_hook(capture_output(module_name))

            def on_step_begin(self, training_args, state, control, **kwargs):
                step = int(state.global_step) + 1
                active = tuple(int(v) for v in self.lisa.active_layers_indices)
                if len(active) != 2 or len(set(active)) != 2:
                    raise AssertionError('LISA must activate exactly two distinct layers')
                if step <= 3:
                    metadata['active_layers'][str(step)] = list(active)
                layers = self.model.get_submodule(self.lisa.layers_attribute)
                self.before_layer_hashes = {}
                if not args.capture_layer_outputs:
                    for layer_index, layer in enumerate(layers):
                        for name, param in self.model.named_parameters():
                            if any(param is member for member in layer.parameters()):
                                self.before_layer_hashes[name] = sha256_array(
                                    tensor_array(param, 'before/' + name))

            def on_pre_optimizer_step(self, training_args, state, control,
                                     optimizer=None, **kwargs):
                optimizer_ids = {id(param) for group in optimizer.param_groups
                                 for param in group['params']}
                if not all(id(param) in optimizer_ids
                           for param in self.model.parameters()):
                    raise AssertionError(
                        'Optimizer omitted a model parameter that LISA may activate')
                step = int(state.global_step) + 1
                self.pre_optimizer_fields = {}
                if args.capture_layer_outputs:
                    self.pre_optimizer_fields['diagnostic_step'] = np.asarray(step, dtype=np.int64)
                    return
                for name, param in self.model.named_parameters():
                    grad = param.grad
                    self.pre_optimizer_fields['grad_none/' + name] = np.asarray(grad is None)
                    if grad is not None:
                        self.pre_optimizer_fields['grad/' + name] = tensor_array(
                            grad, 'grad/' + name)

            def on_step_end(self, training_args, state, control,
                            optimizer=None, **kwargs):
                step = int(state.global_step)
                if not 1 <= step <= 3 or optimizer is None:
                    raise AssertionError('Expected a completed real optimizer step')
                active = set(int(v) for v in self.lisa.active_layers_indices)
                layers = self.model.get_submodule(self.lisa.layers_attribute)
                if args.capture_layer_outputs:
                    fields = {
                        'active_layers': np.asarray(sorted(active), dtype=np.int64),
                        'loss': np.asarray(step_losses.get(step, float('nan'))),
                    }
                    for key in ('input_ids', 'labels', 'attention_mask'):
                        if key in step_inputs.get(step, {}):
                            fields['input/' + key] = tensor_array(
                                step_inputs[step][key], 'input/' + key)
                    if not np.isfinite(fields['loss']).all():
                        raise AssertionError('Missing/non-finite step loss')
                    activations = layer_outputs_by_step.pop(step, {})
                    # The attention module receives hidden_states as a keyword,
                    # so its ordinary forward hook has no positional input.
                    expected_capture_count = 2 * len(layers) + 3 + 2 * 11 + 1
                    if len(activations) != expected_capture_count:
                        raise AssertionError(
                            'Unexpected activation capture count %d; keys=%r' %
                            (len(activations), sorted(activations)))
                    with (args.output / ('activations-step-%d.npz' % step)).open('xb') as stream:
                        np.savez(stream, **activations)
                    arrays_by_step[step] = fields
                    with (args.output / ('step-%d.npz' % step)).open('xb') as stream:
                        np.savez(stream, **fields)
                    return
                parameter_layers = {}
                for layer_index, layer in enumerate(layers):
                    for name, param in self.model.named_parameters():
                        if any(param is member for member in layer.parameters()):
                            parameter_layers[name] = layer_index
                fields = dict(self.pre_optimizer_fields)
                if not fields:
                    raise AssertionError('Missing pre-optimizer gradient capture')
                for key in ('input_ids', 'labels', 'attention_mask'):
                    if key in step_inputs.get(step, {}):
                        fields['input/' + key] = tensor_array(
                            step_inputs[step][key], 'input/' + key)
                fields['active_layers'] = np.asarray(sorted(active), dtype=np.int64)
                changed_counts = {}
                unchanged = {}
                for name, param in self.model.named_parameters():
                    layer_index = parameter_layers.get(name)
                    if param.requires_grad:
                        fields['param/' + name] = tensor_array(param, 'param/' + name)
                    before = self.before_layer_hashes.get(name)
                    if before is not None:
                        after = sha256_array(tensor_array(param, 'after/' + name))
                        changed = before != after
                        if layer_index in active:
                            changed_counts[str(layer_index)] = (
                                changed_counts.get(str(layer_index), 0) + int(changed))
                        else:
                            unchanged[name] = not changed
                            grad_none = bool(self.pre_optimizer_fields['grad_none/' + name])
                            if changed or not grad_none:
                                raise AssertionError('Inactive LISA layer changed/received grad: ' + name)
                    state_map = (optimizer.state[param] if param in optimizer.state else {})
                    fields['state_present/' + name] = np.asarray(bool(state_map))
                    for state_name, value in state_map.items():
                        fields['state/' + name + '/' + str(state_name)] = tensor_array(
                            value, 'state/' + name + '/' + str(state_name),
                            allow_cpu_scalar=True)
                if any(changed_counts.get(str(index), 0) == 0 for index in active):
                    raise AssertionError('An active LISA layer received no parameter update')
                metadata['layer_update_counts'][str(step)] = changed_counts
                metadata['inactive_layer_unchanged'][str(step)] = unchanged
                metadata['optimizer_membership'][str(step)] = sum(
                    len(group['params']) for group in optimizer.param_groups)
                fields['loss'] = np.asarray(step_losses.get(step, float('nan')))
                if not np.isfinite(fields['loss']).all():
                    raise AssertionError('Missing/non-finite step loss')
                arrays_by_step[step] = fields
                path = args.output / ('step-%d.npz' % step)
                with path.open('xb') as stream:
                    np.savez(stream, **fields)

        step_inputs = {}
        step_losses = {}
        original_train = SwiftSft.train

        def observed_train(self, trainer):
            trainer_ref['trainer'] = trainer
            callbacks = trainer.callback_handler.callbacks
            deferred = [(index, callback) for index, callback in enumerate(callbacks)
                        if isinstance(callback, DeferredLISACallback)]
            if len(deferred) != 1 or not hasattr(trainer, 'model'):
                raise AssertionError('Expected one deferred LISA and a fully constructed public Trainer')
            trainer.add_callback(Audit())
            original_loss = trainer.compute_loss

            def recorded_loss(model, inputs, *positional, **keywords):
                step = int(trainer.state.global_step) + 1
                step_inputs[step] = {key: value for key, value in inputs.items()
                                     if key in ('input_ids', 'labels', 'attention_mask')}
                capture_step['value'] = step
                try:
                    result = original_loss(model, inputs, *positional, **keywords)
                finally:
                    capture_step['value'] = None
                loss = result[0] if isinstance(result, tuple) else result
                step_losses[step] = float(loss.detach().float().cpu().item())
                return result

            trainer.compute_loss = recorded_loss
            return original_train(self, trainer)

        SwiftSft.train = observed_train
        cli_args = [
            'swift.cli.sft', '--model', str(args.model), '--model_type', 'qwen2',
            '--torch_dtype', 'float32', '--fp16', 'false', '--bf16', 'false',
            '--attn_impl', 'eager', '--tuner_type', 'full',
            '--lisa_activated_layers', '2', '--lisa_step_interval', '1',
            '--dataset', str(args.dataset), '--split_dataset_ratio', '0',
            '--dataset_shuffle', 'false', '--train_dataloader_shuffle', 'false',
            '--output_dir', str(args.output / 'swift-output'), '--add_version', 'false',
            '--max_steps', str(args.steps), '--max_length', '64',
            '--per_device_train_batch_size', '1', '--gradient_accumulation_steps', '1',
            '--learning_rate', '0.00001', '--lr_scheduler_type', 'constant',
            '--optim', 'adamw_torch', '--weight_decay', '0.01',
            '--gradient_checkpointing', 'false', '--dataloader_num_workers', '0',
            '--report_to', 'none', '--save_strategy', 'no', '--logging_steps', '1',
            '--eval_strategy', 'no', '--seed', str(args.seed), '--data_seed', str(args.seed),
            '--check_model', 'false', '--use_logits_to_keep', 'false']
        sys.argv = cli_args
        runpy.run_module('swift.cli.sft', run_name='__main__')
        if (choice_state['index'] != args.steps + 1
                or sorted(arrays_by_step) != list(range(1, args.steps + 1))):
            raise AssertionError('Public CLI did not perform the expected LISA selection/steps')
        expected_layers = {str(step): list(choices[step]) for step in range(1, args.steps + 1)}
        if metadata['active_layers'] != expected_layers:
            raise AssertionError('Unexpected per-step LISA masks: ' + repr(metadata['active_layers']))
        metadata.update(runtime=args.runtime, seed=args.seed,
                        model_path=str(args.model), dataset_path=str(args.dataset),
                        model_files_sha256={'model.safetensors': sha256_file(args.model / 'model.safetensors'),
                                            'config.json': sha256_file(args.model / 'config.json'),
                                            '.mdl': sha256_file(args.model / '.mdl'),
                                            '.mv': sha256_file(args.model / '.mv')},
                        dataset_sha256=sha256_file(args.dataset),
                        steps=args.steps, full_tuner=True, dtype='float32',
                        lisa_activated_layers=2, lisa_step_interval=1,
                        swift_version=importlib.metadata.version('ms-swift'),
                        torch_version=torch.__version__,
                        transformers_version=importlib.metadata.version('transformers'),
                        device_name=torch.cuda.get_device_name(),
                        optimizer='adamw_torch', learning_rate=1e-5,
                        max_length=64, batch_size=1, gradient_accumulation_steps=1)
        if jt is not None:
            metadata['fallback_before'] = fallback_before
            metadata['fallback_after'] = int(jt.core.backend_fallback_count())
            if metadata['fallback_after'] != fallback_before:
                raise AssertionError('Jittor backend fallback occurred')
            # framework_identity() already checked the installed VCS receipt
            # against the current repository training-protocol pin. Revalidate
            # that same pinned commit after training, rather than a stale base
            # pin that predates the candidate source update.
            framework_pin = framework_receipts['jittor']['commit']
            if framework_receipts['jittor-compat']['commit'] != framework_pin:
                raise AssertionError('Jittor and jittor-compat receipts use different commits')
            validate_framework_identity(framework_receipts, framework_pin)
            metadata['framework_receipts'] = framework_receipts
        (args.output / 'run.json').write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print('LISA_PUBLIC_SFT_PASS', json.dumps({
            'runtime': args.runtime, 'seed': args.seed, 'steps': args.steps,
            'fallback': None if jt is None else metadata['fallback_after']}), flush=True)


if __name__ == '__main__':
    main()
