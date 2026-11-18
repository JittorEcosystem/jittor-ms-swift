"""Runtime-only strict observer for public Swift GKD; no loss replacement."""
import hashlib
import json
import os

import numpy as np
from transformers import TrainerCallback


def _array(value):
    return np.asarray(value.detach().cpu().numpy())


def _digest(value):
    return hashlib.sha256(_array(value).tobytes(order='C')).hexdigest()


def _record(stage, **values):
    path = os.environ['T04_GKD_TRACE']
    with open(path, 'a', encoding='utf-8') as stream:
        stream.write(json.dumps({'stage': stage, **values}, sort_keys=True, default=str) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


class StrictGkdCallback(TrainerCallback):
    instances = []

    def __init__(self, args, trainer):
        self.trainer = trainer
        self.audit = {'optimizer_steps': 0}
        type(self).instances.append(self)

    def on_train_begin(self, args, state, control, **kwargs):
        trainer = self.trainer
        if type(trainer).__module__ != 'swift.rlhf_trainers.gkd_trainer' or type(trainer).__name__ != 'GKDTrainer':
            raise AssertionError(f'wrong public trainer: {type(trainer)}')
        if type(trainer.args).__module__ != 'swift.rlhf_trainers.arguments' or type(trainer.args).__name__ != 'GKDConfig':
            raise AssertionError(f'wrong public GKD config: {type(trainer.args)}')
        if trainer.args.fp16 is not False or trainer.args.bf16 is not False:
            raise AssertionError('GKD run must explicitly use FP32')
        if str(trainer.model.dtype).split('.')[-1] != 'float32':
            raise AssertionError(f'student dtype is not FP32: {trainer.model.dtype}')
        if trainer.args.max_steps != 1 or trainer.args.per_device_train_batch_size != 1:
            raise AssertionError('expected one optimizer step and batch size 1')
        if float(trainer.lmbda) != 1.0 or trainer._is_self_distillation:
            raise AssertionError('must use student rollout and a distinct frozen teacher')
        if trainer.teacher_model is None or trainer.teacher_model is trainer.model:
            raise AssertionError('distinct local teacher model is required')
        if any(str(p.dtype).split('.')[-1] != 'float32' for p in trainer.teacher_model.parameters()):
            raise AssertionError('teacher parameters must all be FP32')
        if any('cuda:0' not in str(p.device) for p in trainer.teacher_model.parameters()):
            raise AssertionError('teacher parameters must be on CUDA:0')
        named = list(trainer.model.named_parameters())
        self.trainable = [(name, param) for name, param in named if param.requires_grad]
        self.frozen = [(name, param) for name, param in named if not param.requires_grad]
        if not self.trainable or any('lora_' not in name.lower() for name, _ in self.trainable):
            raise AssertionError('only LoRA parameters may be trainable')
        if any(str(param.dtype).split('.')[-1] != 'float32' for _, param in named):
            raise AssertionError('all student parameters must be FP32')
        if any('cuda:0' not in str(param.device) for _, param in named):
            raise AssertionError('all student parameters must be on CUDA:0')
        self.audit.update({
            'trainer_class': f'{type(trainer).__module__}.{type(trainer).__name__}',
            'config_class': f'{type(trainer.args).__module__}.{type(trainer.args).__name__}',
            'teacher_class': f'{type(trainer.teacher_model).__module__}.{type(trainer.teacher_model).__name__}',
            'teacher_is_distinct': trainer.teacher_model is not trainer.model,
            'student_dtype': str(trainer.model.dtype),
            'teacher_dtypes': sorted({str(p.dtype) for p in trainer.teacher_model.parameters()}),
            'teacher_devices': sorted({str(p.device) for p in trainer.teacher_model.parameters()}),
            'trainable_names': [name for name, _ in self.trainable],
            'frozen_base_hashes_before': {name: _digest(param) for name, param in self.frozen},
            'teacher_eval': not trainer.teacher_model.training,
            'lmbda': float(trainer.lmbda), 'gkd_logits_topk': trainer.gkd_logits_topk,
        })
        _record('trainer_identity', **self.audit)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.audit['optimizer_steps']:
            raise AssertionError('expected exactly one optimizer step')
        gradients = []
        self.before = {}
        for name, param in self.trainable:
            if param.grad is None:
                raise AssertionError(f'missing LoRA gradient: {name}')
            grad = _array(param.grad)
            if not np.isfinite(grad).all():
                raise AssertionError(f'non-finite LoRA gradient: {name}')
            gradients.append(grad)
            self.before[name] = _array(param).copy()
        teacher_params = list(self.trainer.teacher_model.parameters())
        if any(param.grad is not None for param in teacher_params):
            raise AssertionError('frozen teacher accumulated gradients')
        optimizer = kwargs.get('optimizer') or getattr(self.trainer, 'optimizer', None)
        raw_optimizer = getattr(optimizer, 'optimizer', optimizer)
        optimizer_ids = {id(param) for group in raw_optimizer.param_groups for param in group['params']}
        trainable_ids = {id(param) for _, param in self.trainable}
        teacher_ids = {id(param) for param in teacher_params}
        if optimizer_ids != trainable_ids or optimizer_ids & teacher_ids:
            raise AssertionError('optimizer must contain exactly the trainable student LoRA parameters')
        self.audit['gradient_finite'] = True
        self.audit['gradient_nonzero'] = any(np.any(grad != 0) for grad in gradients)
        self.audit['gradient_l2'] = float(np.sqrt(sum(float(np.square(g, dtype=np.float64).sum()) for g in gradients)))
        if not self.audit['gradient_nonzero']:
            raise AssertionError('all LoRA gradients are zero')
        _record('pre_optimizer', global_step=int(state.global_step), gradient_l2=self.audit['gradient_l2'],
                gradient_nonzero=True, trainable_count=len(self.trainable),
                teacher_gradient_absent=True, optimizer_only_student_lora=True)

    def on_optimizer_step(self, args, state, control, **kwargs):
        deltas = []
        for name, param in self.trainable:
            current = _array(param)
            if not np.isfinite(current).all():
                raise AssertionError(f'non-finite updated LoRA parameter: {name}')
            deltas.append(current - self.before[name])
        self.audit['optimizer_steps'] += 1
        self.audit['update_finite'] = True
        self.audit['update_nonzero'] = any(np.any(delta != 0) for delta in deltas)
        self.audit['update_l2'] = float(np.sqrt(sum(float(np.square(d, dtype=np.float64).sum()) for d in deltas)))
        self.audit['frozen_base_hashes_after'] = {name: _digest(param) for name, param in self.frozen}
        self.audit['base_unchanged'] = self.audit['frozen_base_hashes_before'] == self.audit['frozen_base_hashes_after']
        if not self.audit['update_nonzero'] or not self.audit['base_unchanged']:
            raise AssertionError('LoRA must update and frozen student base must remain unchanged')
        _record('optimizer_step', **self.audit)
