"""Runtime observer for public Swift pretraining; observes the actual Trainer callbacks only."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from transformers import TrainerCallback


def _array(value):
    return np.asarray(value.detach().cpu().numpy())


def _digest(value):
    return hashlib.sha256(_array(value).tobytes(order='C')).hexdigest()


def _emit(event, **fields):
    path = Path(os.environ['T04_PRETRAIN_TRACE'])
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps({'event': event, **fields}, sort_keys=True, default=str) + '\n')
        f.flush()
        os.fsync(f.fileno())


class StrictPretrainCallback(TrainerCallback):
    instances = []

    def __init__(self, args, trainer):
        self.trainer = trainer
        self.steps = 0
        self.updates = 0
        self.skips = 0
        self.clip_calls = 0
        self.last_clip = None
        type(self).instances.append(self)

    def on_train_begin(self, args, state, control, **kwargs):
        t = self.trainer
        if (type(t).__module__, type(t).__name__) != ('swift.trainers.seq2seq_trainer', 'Seq2SeqTrainer'):
            raise AssertionError(f'public Pretrain route did not resolve to Swift Seq2SeqTrainer: {type(t)}')
        if t.template.use_chat_template is not False:
            raise AssertionError('runtime Swift template unexpectedly enables chat masking')
        if args.use_logits_to_keep is not False:
            raise AssertionError('runtime Swift trainer did not retain public use_logits_to_keep=False')
        if args.max_steps != 8 or args.per_device_train_batch_size != 1 or args.gradient_accumulation_steps != 1:
            raise AssertionError('expected eight scaler attempts with batch=1 and accumulation=1')
        if args.fp16 is not True or args.bf16 is not False:
            raise AssertionError('expected public FP16 AMP trainer configuration')
        named = list(t.model.named_parameters())
        self.trainable = [(n, p) for n, p in named if p.requires_grad]
        self.frozen = [(n, p) for n, p in named if not p.requires_grad]
        if not self.trainable or not self.frozen:
            raise AssertionError('LoRA trainable and frozen base parameter groups must both be nonempty')
        if any('lora_' not in n.lower() for n, _ in self.trainable):
            raise AssertionError('only LoRA parameters may be trainable')
        if any(str(p.dtype).split('.')[-1] != 'float32' for _, p in named):
            raise AssertionError('all model parameters must be FP32')
        if any('cuda:0' not in str(p.device) for _, p in named):
            raise AssertionError('all model parameters must reside on CUDA:0')
        if any(p.grad is not None for _, p in named):
            raise AssertionError('gradient unexpectedly exists before the first optimizer step')
        sample = t.train_dataset[0]
        input_ids, labels = sample.get('input_ids'), sample.get('labels')
        if hasattr(input_ids, 'detach'): input_ids = input_ids.detach().cpu().tolist()
        if hasattr(labels, 'detach'): labels = labels.detach().cpu().tolist()
        input_ids = [int(x) for x in input_ids]
        labels = [int(x) for x in labels]
        if len(input_ids) != len(labels) or not input_ids or any(y == -100 for y in labels):
            raise AssertionError('pretrain labels must cover every non-padding input token')
        if input_ids != labels:
            raise AssertionError('pretrain loss_scale=all must label every input token exactly')
        runtime_loss_scale = t.template.loss_scale
        if getattr(runtime_loss_scale, 'base_strategy', None) != 'all':
            raise AssertionError(f'expected runtime loss_scale base strategy all, got {runtime_loss_scale!r}')
        self.base_before = {n: _digest(p) for n, p in self.frozen}
        scaler = t.accelerator.scaler
        if scaler is None or float(scaler.get_scale()) != 65536.0:
            raise AssertionError('expected default FP16 GradScaler initial scale 65536')
        _emit('trainer_identity', trainer=f'{type(t).__module__}.{type(t).__name__}',
              config=f'{type(args).__module__}.{type(args).__name__}', loss_scale=runtime_loss_scale.base_strategy,
              use_chat_template=t.template.use_chat_template, use_logits_to_keep=args.use_logits_to_keep, model_dtype=str(t.model.dtype),
              cuda_devices=sorted({str(p.device) for _, p in named}),
              trainable_names=[n for n, _ in self.trainable], frozen_count=len(self.frozen), full_token_label_count=len(labels),
              full_token_labels_match_input=True, base_sha256_before=self.base_before,
              fp16=args.fp16, bf16=args.bf16, initial_amp_scale=float(scaler.get_scale()))
        self._original_backward = t.accelerator.backward

        def observed_backward(loss, **backward_kwargs):
            _emit('before_backward', loss_type=f'{type(loss).__module__}.{type(loss).__name__}',
                  loss_dtype=str(getattr(loss, 'dtype', None)),
                  loss_requires_grad=bool(getattr(loss, 'requires_grad', False)),
                  scale=float(scaler.get_scale()))
            result = self._original_backward(loss, **backward_kwargs)
            raw_opt = getattr(t.optimizer, 'optimizer', t.optimizer)
            groups = list(raw_opt.param_groups)
            slots = [g for group in groups for g in group.get('grads', ())]
            _emit('after_backward', optimizer_group_count=len(groups),
                  optimizer_gradient_slots=len(slots),
                  optimizer_valid_gradient_slots=sum(g is not None for g in slots),
                  model_grad_slots=sum(param.grad is not None for _, param in self.trainable),
                  optimizer_backward_count=int(getattr(raw_opt, 'n_step', -1)),
                  scaler_initialized=bool(getattr(scaler, '_scale_initialized', False)))
            return result

        t.accelerator.backward = observed_backward
        self._original_clip_grad_norm = t.accelerator.clip_grad_norm_

        def observed_clip_grad_norm(parameters, *clip_args, **clip_kwargs):
            # Observe the actual Swift -> Accelerate -> GradScaler clip call.
            # The bound public method is delegated exactly once; no gradient,
            # scaler, optimizer, or model value is assigned by this observer.
            parameters = list(parameters)
            raw_opt = getattr(t.optimizer, 'optimizer', t.optimizer)
            slots_before = [g for group in raw_opt.param_groups for g in group.get('grads', ())]
            nonfinite_before = sum(not np.isfinite(_array(g)).all() for g in slots_before if g is not None)
            result = self._original_clip_grad_norm(parameters, *clip_args, **clip_kwargs)
            slots_after = [g for group in raw_opt.param_groups for g in group.get('grads', ())]
            scaler_state = getattr(scaler, '_optimizer_states', {}).get(id(raw_opt), {})
            found_inf_var = scaler_state.get('found_inf_var')
            self.clip_calls += 1
            self.last_clip = {
                'valid_before': sum(g is not None for g in slots_before),
                'nonfinite_before': nonfinite_before,
                'valid_after': sum(g is not None for g in slots_after),
                'norm_is_nan': bool(result.isnan().item()),
                'found_inf': bool(scaler_state.get('found_inf', False)),
                'found_inf_var': None if found_inf_var is None else bool(found_inf_var.item()),
            }
            _emit('clip_boundary', optimizer_gradient_slots_before=len(slots_before),
                  optimizer_valid_gradient_slots_before=sum(g is not None for g in slots_before),
                  nonfinite_gradient_slots_before=nonfinite_before,
                  optimizer_valid_gradient_slots_after=sum(g is not None for g in slots_after),
                  model_grad_slots_after=sum(p.grad is not None for _, p in self.trainable),
                  norm=float(result.item()), norm_is_nan=bool(result.isnan().item()),
                  scaler_stage=str(scaler_state.get('stage')),
                  scaler_found_inf=bool(scaler_state.get('found_inf', False)),
                  scaler_found_inf_var=(None if found_inf_var is None else bool(found_inf_var.item())),
                  scale=float(scaler.get_scale()))
            return result

        t.accelerator.clip_grad_norm_ = observed_clip_grad_norm

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.steps >= 8:
            raise AssertionError('more than eight pre-optimizer observations')
        self.before = {}
        grads = []
        optimizer = kwargs.get('optimizer') or getattr(self.trainer, 'optimizer', None)
        raw = getattr(optimizer, 'optimizer', optimizer)
        if raw is None or not callable(getattr(raw, 'find_grad', None)):
            raise AssertionError('public optimizer does not expose Jittor find_grad')
        groups = list(raw.param_groups)
        opt_params = [p for group in groups for p in group['params']]
        train_ids = {id(p) for _, p in self.trainable}
        opt_ids = {id(p) for p in opt_params}
        opt_grads = [g for group in groups for g in group.get('grads', ())]
        _emit('gradient_boundary', global_step=int(state.global_step),
              model_trainable_count=len(self.trainable), optimizer_parameter_count=len(opt_params),
              optimizer_trainable_identity_overlap=len(train_ids & opt_ids),
              optimizer_group_count=len(groups), optimizer_gradient_slots=len(opt_grads),
              optimizer_valid_gradient_slots=sum(g is not None for g in opt_grads),
              model_grad_slots=sum(p.grad is not None for _, p in self.trainable),
              first_model_parameter_id=id(self.trainable[0][1]),
              first_optimizer_parameter_id=id(opt_params[0]) if opt_params else None,
              first_model_shape=list(self.trainable[0][1].shape),
              first_optimizer_shape=list(opt_params[0].shape) if opt_params else None,
              first_gradient_shape=list(opt_grads[0].shape) if opt_grads and opt_grads[0] is not None else None,
              optimizer_type=f'{type(raw).__module__}.{type(raw).__name__}',
              scaler_scale=float(self.trainer.accelerator.scaler.get_scale()))
        if opt_ids != train_ids:
            raise AssertionError('optimizer must contain exactly the LoRA trainable parameters')
        if self.clip_calls != self.steps + 1 or self.last_clip is None:
            raise AssertionError('missing or duplicate public clip observation')
        if len(opt_grads) == len(self.trainable) and all(g is None for g in opt_grads):
            # Swift intentionally clears gradients when the returned norm is
            # NaN. Accept that only with the actual pre-clip nonfinite tensor
            # and GradScaler overflow witness; on_optimizer_step still requires
            # zero parameter update and a strictly smaller scale.
            clip = self.last_clip
            if not (clip['valid_before'] == len(self.trainable)
                    and clip['nonfinite_before'] > 0
                    and clip['valid_after'] == 0
                    and clip['norm_is_nan']
                    and (clip['found_inf'] or clip['found_inf_var'] is True)):
                raise AssertionError('LoRA gradients vanished without proven overflow and NaN clip')
            self.before = {name: _array(param).copy() for name, param in self.trainable}
            self.grad_finite = False
            self.grad_nonzero = False
            self.scale_before = float(self.trainer.accelerator.scaler.get_scale())
            if self.scale_before <= 2048.0:
                raise AssertionError('cleared overflow persisted after known scale convergence')
            _emit('pre_optimizer', index=self.steps + 1, global_step=int(state.global_step),
                  gradient_tensors=0, gradient_finite=False, gradient_nonzero=False,
                  nonfinite_tensors=clip['nonfinite_before'], scale_before=self.scale_before,
                  optimizer_only_lora=True, overflow_cleared=True)
            return
        for name, param in self.trainable:
            try:
                grad = raw.find_grad(param)
            except (RuntimeError, KeyError) as exc:
                raise AssertionError(f'missing optimizer-managed LoRA gradient: {name}') from exc
            if grad is None:
                raise AssertionError(f'missing optimizer-managed LoRA gradient: {name}')
            g = _array(grad)
            grads.append(g)
            self.before[name] = _array(param).copy()
        opt_ids = {id(p) for group in raw.param_groups for p in group['params']}
        train_ids = {id(p) for _, p in self.trainable}
        if opt_ids != train_ids:
            raise AssertionError('optimizer must contain exactly the LoRA trainable parameters')
        self.grad_finite = all(np.isfinite(g).all() for g in grads)
        self.grad_nonzero = any(np.any(g != 0) for g in grads)
        self.scale_before = float(self.trainer.accelerator.scaler.get_scale())
        if self.grad_finite and not self.grad_nonzero:
            raise AssertionError('all finite LoRA gradients are zero')
        if not self.grad_finite and self.scale_before <= 2048.0:
            raise AssertionError('nonfinite gradient persisted after known scale convergence')
        _emit('pre_optimizer', index=self.steps + 1, global_step=int(state.global_step),
              gradient_tensors=len(grads), gradient_finite=self.grad_finite,
              gradient_nonzero=self.grad_nonzero, nonfinite_tensors=sum(not np.isfinite(g).all() for g in grads),
              scale_before=self.scale_before, optimizer_only_lora=True, overflow_cleared=False)

    def on_optimizer_step(self, args, state, control, **kwargs):
        changed = 0
        for name, param in self.trainable:
            val = _array(param)
            if not np.isfinite(val).all():
                raise AssertionError(f'non-finite updated LoRA parameter: {name}')
            changed += int(np.any(val != self.before[name]))
        base_after = {n: _digest(p) for n, p in self.frozen}
        if base_after != self.base_before:
            raise AssertionError('frozen base changed during LoRA pretraining')
        scale_after = float(self.trainer.accelerator.scaler.get_scale())
        if self.grad_finite:
            if changed == 0:
                raise AssertionError('finite nonzero LoRA gradients produced no update')
            self.updates += 1
        else:
            if changed != 0 or scale_after >= self.scale_before:
                raise AssertionError('overflow neither skipped optimizer nor backed off scaler')
            self.skips += 1
        self.steps += 1
        _emit('optimizer_step', index=self.steps, global_step=int(state.global_step),
              scale_before=self.scale_before, scale_after=scale_after,
              skipped=not self.grad_finite, lora_tensors_changed=changed,
              base_unchanged=True, base_sha256_after=base_after)

    def on_train_end(self, args, state, control, **kwargs):
        self.trainer.accelerator.backward = self._original_backward
        self.trainer.accelerator.clip_grad_norm_ = self._original_clip_grad_norm
        if self.steps != 8 or self.updates < 1 or self.skips < 1:
            raise AssertionError(f'FP16 scaler did not show eight attempts, overflow recovery and real update: '
                                 f'{self.steps}/{self.skips}/{self.updates}')
        if {n: _digest(p) for n, p in self.frozen} != self.base_before:
            raise AssertionError('frozen base changed before train end')
        _emit('train_end', global_step=int(state.global_step), observed_steps=self.steps,
              optimizer_updates=self.updates, overflow_skips=self.skips, base_unchanged=True)

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and 'loss' in logs:
            value = float(logs['loss'])
            _emit('loss', global_step=int(state.global_step), loss=value)


from swift.callbacks import callbacks_map
callbacks_map['t04_strict_pretrain_fp16_scaler_audit'] = StrictPretrainCallback
