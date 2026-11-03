"""Read-only observations of the public Swift DoRA training path."""
import json
import os
from pathlib import Path
import numpy as np
from swift.callbacks import TrainerCallback, callbacks_map

class DoRAFrozenAudit(TrainerCallback):
    def __init__(self, args, trainer):
        super().__init__(args, trainer)
        self.root = Path(os.environ['DORA_EVIDENCE']) / f"rank{os.environ['RANK']}"
        self.root.mkdir(parents=True, exist_ok=False)
        self.trainer = trainer
        self.model = None
        self.names = None
        self.events = []

    def snapshot(self, label, state, gradients=False):
        assert self.model is not None
        params = dict(self.model.named_parameters())
        assert tuple(n for n, p in params.items() if p.requires_grad) == self.names
        arrays = {}
        for name in self.names:
            p = params[name]
            x = p.grad if gradients else p
            if x is None:
                assert not gradients, name
                continue
            value = x.detach().cpu().numpy().copy()
            assert np.isfinite(value).all(), name
            arrays[name] = value
        assert arrays
        path = self.root / f'{label}-step{int(state.global_step)}.npz'
        assert not path.exists(), path
        np.savez(path, **arrays)
        self.events.append({'event': label, 'step': int(state.global_step), 'file': path.name, 'keys': list(arrays)})

    def frozen_snapshot(self, label, state):
        assert self.model is not None
        values = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                values['param:'+name] = param.detach().cpu().numpy().copy()
        for name, buffer in self.model.named_buffers():
            values['buffer:'+name] = buffer.detach().cpu().numpy().copy()
        assert values
        assert all(np.isfinite(v).all() for v in values.values())
        path = self.root / f'frozen-{label}-step{int(state.global_step)}.npz'
        assert not path.exists()
        np.savez(path, **values)
        self.events.append({'event':'frozen-'+label,'step':int(state.global_step),'file':path.name,'keys':list(values)})

    def on_train_begin(self, args, state, control, **kwargs):
        original_compute_loss = self.trainer.compute_loss
        def observed_compute_loss(model, inputs, *extra, **options):
            step = int(self.trainer.state.global_step)
            path = self.root / f'batch-step{step}.npz'
            if step < int(os.environ.get("DORA_AUDIT_BATCH_STEPS", "8")) and not path.exists():
                arrays = {name: value.detach().cpu().numpy().copy()
                          for name, value in inputs.items() if hasattr(value, 'detach')}
                assert {'input_ids', 'labels'} <= set(arrays), sorted(arrays)
                np.savez(path, **arrays)
            return original_compute_loss(model, inputs, *extra, **options)
        self.trainer.compute_loss = observed_compute_loss
        self.model = kwargs['model']
        import socket
        import torch
        import torch.distributed as dist
        parameter = next(self.model.parameters())
        context = {
            'hostname': socket.gethostname(),
            'rank': int(os.environ['RANK']),
            'local_rank': int(os.environ['LOCAL_RANK']),
            'world_size': int(os.environ['WORLD_SIZE']),
            'parameter_device': str(parameter.device),
            'torch_module': str(getattr(torch, '__file__', None)),
            'torch_version': str(getattr(torch, '__version__', None)),
            'process_group_initialized': bool(dist.is_available() and dist.is_initialized()),
            'process_group_backend': (str(dist.get_backend()).lower()
                                      if dist.is_available() and dist.is_initialized()
                                      else None),
            'fallback_policy': os.environ.get('backend_fallback'),
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'cuda_available': bool(torch.cuda.is_available()),
            'cuda_device_name': torch.cuda.get_device_name(parameter.device) if parameter.device.type == 'cuda' else None,
        }
        if hasattr(torch, '__jittor_version__'):
            import jittor as jt
            self.fallback_count_at_start = int(jt.core.backend_fallback_count())
            context.update({'runtime': 'jittor-shim', 'provider': 'cuda',
                            'fallback_count_at_start': self.fallback_count_at_start})
        else:
            context.update({'runtime': 'torch', 'provider': 'cuda'})
        self.events.append({'event': 'runtime-context', **context})
        self.names = tuple(n for n, p in self.model.named_parameters() if p.requires_grad)
        assert self.names
        self.snapshot('initial', state)
        self.frozen_snapshot('initial', state)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.snapshot('gradient', state, gradients=True)
        self.snapshot('pre', state)

    def on_optimizer_step(self, args, state, control, **kwargs):
        self.snapshot('post', state)

    def on_log(self, args, state, control, logs=None, **kwargs):
        self.events.append({'event': 'log', 'step': int(state.global_step), 'logs': dict(logs or {})})

    def on_train_end(self, args, state, control, **kwargs):
        self.snapshot('final', state)
        self.frozen_snapshot('final', state)
        import torch
        if hasattr(torch, '__jittor_version__'):
            import jittor as jt
            count = int(jt.core.backend_fallback_count())
            delta = count - self.fallback_count_at_start
            self.events.append({'event': 'fallback', 'count_before': self.fallback_count_at_start,
                                'count_after': count, 'delta': delta})
            assert delta == 0, f'backend fallback during training: {delta}'
        (self.root / 'events.json').write_text(json.dumps(self.events, indent=2, allow_nan=False) + '\n')

assert 'ia3_frozen_audit' not in callbacks_map
callbacks_map['ia3_frozen_audit'] = DoRAFrozenAudit

class DoRADeviceAudit(DoRAFrozenAudit):
    def __init__(self,args,trainer):
        super().__init__(args,trainer)
        self.device_events=[]
        self.hook=None
        self.full_output_hook=None

    def meta(self,x):
        location=getattr(x,'location',None)
        before=str(location()) if callable(location) else None
        before_device=str(x.device)
        if before=='none':
            sync=getattr(x,'sync',None)
            assert callable(sync), type(x)
            sync()
        d={'device':str(x.device),'dtype':str(x.dtype),'shape':list(x.shape)}
        if callable(location):
            d['location_before']=before
            d['location']=str(location())
            assert d['location']==('cpu' if before_device=='cpu' else 'device'),d
        return d

    def walk(self,x,prefix):
        import torch
        if torch.is_tensor(x):return {prefix:self.meta(x)}
        if isinstance(x,dict):
            out={}
            for k,v in x.items():out.update(self.walk(v,prefix+'.'+str(k)))
            return out
        if isinstance(x,(tuple,list)):
            out={}
            for i,v in enumerate(x):out.update(self.walk(v,prefix+'.'+str(i)))
            return out
        return {}

    def value_walk(self,x,prefix):
        import torch
        if torch.is_tensor(x):
            value=x.detach().cpu().numpy().copy()
            assert np.isfinite(value).all(),prefix
            return {prefix:value}
        if isinstance(x,dict):
            out={}
            for k,v in x.items():out.update(self.value_walk(v,prefix+'.'+str(k)))
            return out
        if isinstance(x,(tuple,list)):
            out={}
            for i,v in enumerate(x):out.update(self.value_walk(v,prefix+'.'+str(i)))
            return out
        return {}

    def record(self,kind,step,tensors):
        assert tensors,kind
        self.device_events.append({'kind':kind,'step':int(step),'tensors':tensors})

    def on_train_begin(self,args,state,control,**kwargs):
        super().on_train_begin(args,state,control,**kwargs)
        self.record('parameters-initial',state.global_step,{n:self.meta(p) for n,p in self.model.named_parameters()})
        original=self.trainer.compute_loss
        def observed_loss(model,inputs,*extra,**options):
            self.record('compute-input',self.trainer.state.global_step,self.walk(inputs,'inputs'))
            result=original(model,inputs,*extra,**options)
            self.record('compute-output',self.trainer.state.global_step,self.walk(result,'result'))
            return result
        self.trainer.compute_loss=observed_loss
        target=self.model.get_base_model() if callable(getattr(self.model,'get_base_model',None)) else self.model
        self.device_events.append({'kind':'forward-owner','class':type(target).__module__+'.'+type(target).__qualname__})
        def after(module,args,kwargs,output):
            tensors=self.walk(output,'forward')
            if tensors:self.record('forward-output',self.trainer.state.global_step,tensors)
        self.hook=target.register_forward_hook(after,with_kwargs=True)
        def save_full_output(module,args,kwargs,output):
            values=self.value_walk(output,'model_output')
            if not values:return
            step=int(self.trainer.state.global_step)
            tensors=self.walk(output,'model_output')
            if tensors:self.record('forward-output',step,tensors)
            path=self.root/f'forward-values-step{step}.npz'
            assert not path.exists(),path
            np.savez(path,**values)
            self.events.append({'event':'forward-values','step':step,'file':path.name,'keys':list(values)})
        self.full_output_hook=self.model.register_forward_hook(save_full_output,with_kwargs=True)

    def on_pre_optimizer_step(self,args,state,control,**kwargs):
        self.record('trainable-parameters',state.global_step,{n:self.meta(p) for n,p in self.model.named_parameters() if p.requires_grad})
        self.record('gradients',state.global_step,{n:self.meta(p.grad) for n,p in self.model.named_parameters() if p.requires_grad and p.grad is not None})
        super().on_pre_optimizer_step(args,state,control,**kwargs)

    def on_optimizer_step(self,args,state,control,**kwargs):
        super().on_optimizer_step(args,state,control,**kwargs)
        optimizer=self.trainer.optimizer
        tensors={}
        for i,p in enumerate(p for p in self.model.parameters() if p.requires_grad):
            for k,v in optimizer.state.get(p,{}).items():
                tensors.update(self.walk(v,f'param{i}.{k}'))
        self.record('optimizer-state',state.global_step,tensors)
        values={}; scalars={}
        for name,p in self.model.named_parameters():
            if not p.requires_grad:continue
            for key,value in optimizer.state.get(p,{}).items():
                path=f'{name}::{key}'
                if hasattr(value,'detach'):
                    array=value.detach().cpu().numpy().copy()
                    assert np.isfinite(array).all(),path
                    values[path]=array
                elif isinstance(value,(int,float,str,bool)) or value is None:
                    scalars[path]=value
                else:
                    raise TypeError(f'unsupported optimizer state {path}: {type(value)}')
        assert values, 'optimizer state values were not captured'
        value_path=self.root/f'optimizer-values-step{int(state.global_step)}.npz'
        scalar_path=self.root/f'optimizer-scalars-step{int(state.global_step)}.json'
        assert not value_path.exists() and not scalar_path.exists()
        np.savez(value_path,**values)
        (self.root/f'optimizer-scalars-step{int(state.global_step)}.json').write_text(json.dumps(scalars,sort_keys=True,allow_nan=False)+'\n')

    def on_train_end(self,args,state,control,**kwargs):
        self.hook.remove()
        self.full_output_hook.remove()
        self.record('parameters-final',state.global_step,{n:self.meta(p) for n,p in self.model.named_parameters()})
        (self.root/'devices.json').write_text(json.dumps(self.device_events,indent=2)+'\n')
        super().on_train_end(args,state,control,**kwargs)

assert 'ia3_materialized_audit' not in callbacks_map
callbacks_map['ia3_materialized_audit']=DoRADeviceAudit

class SwiftDoRAAudit(DoRADeviceAudit):
    def on_train_begin(self, args, state, control, **kwargs):
        source_text = os.environ.get('ADAPTER_INITIAL_STATE')
        if source_text:
            import torch
            source = Path(source_text)
            model = kwargs['model']
            params = dict(model.named_parameters())
            names = tuple(n for n, p in params.items() if p.requires_grad)
            assert names
            frozen = {n: p.detach().cpu().numpy().copy() for n, p in params.items() if not p.requires_grad}
            optimizer = kwargs['optimizer']
            optimizer_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
            assert all(id(params[n]) in optimizer_ids for n in names)
            with np.load(source, allow_pickle=False) as initial:
                assert set(initial.files) == set(names), (set(initial.files), names)
                with torch.no_grad():
                    for name in names:
                        p = params[name]
                        value = initial[name]
                        assert tuple(p.shape) == value.shape and str(p.dtype).endswith(str(value.dtype))
                        p.copy_(torch.from_numpy(value).to(p.device))
                        assert np.array_equal(p.detach().cpu().numpy(), value)
            assert all(np.array_equal(params[n].detach().cpu().numpy(), v) for n, v in frozen.items())
            root = Path(os.environ['DORA_EVIDENCE']) / f"rank{os.environ['RANK']}"
            root.mkdir(parents=True, exist_ok=True)
            (root / 'initial-lock.json').write_text(json.dumps({
                'source': str(source), 'trainable_count': len(names), 'frozen_count': len(frozen),
                'optimizer_references_intact': True, 'initial_exact': True, 'frozen_exact': True
            }, indent=2) + '\n')
        super().on_train_begin(args, state, control, **kwargs)

assert 'swift_llamapro_audit' not in callbacks_map
callbacks_map['swift_llamapro_audit'] = SwiftDoRAAudit


class SwiftDoRAGradientPathAudit(SwiftDoRAAudit):
    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        self.path_probe = {}
        self.path_hooks = []
        def snapshot(x):
            value = x.detach().cpu().numpy().copy()
            assert np.isfinite(value).all()
            return value
        for name, module in self.model.named_modules():
            if not (name.endswith('.q_proj') or name.endswith('.v_proj')):
                continue
            def observe(mod, inputs, output, name=name):
                assert len(inputs) and hasattr(inputs[0], 'detach'), (name, type(inputs))
                assert hasattr(output, 'detach'), (name, type(output))
                assert name not in self.path_probe, 'target called more than once: '+name
                self.path_probe[name] = {'input': snapshot(inputs[0]), 'output': snapshot(output)}
                self.record('dora-path-forward', self.trainer.state.global_step,
                            {name+'.input': self.meta(inputs[0]), name+'.output': self.meta(output)})
                if inputs[0].requires_grad:
                    def input_grad(grad, name=name):
                        self.path_probe[name]['input_grad'] = snapshot(grad)
                        self.record('dora-path-input-gradient', self.trainer.state.global_step,
                                    {name+'.input_grad': self.meta(grad)})
                        return grad
                    inputs[0].register_hook(input_grad)
                if output.requires_grad:
                    def output_grad(grad, name=name):
                        self.path_probe[name]['output_grad'] = snapshot(grad)
                        self.record('dora-path-output-gradient', self.trainer.state.global_step,
                                    {name+'.output_grad': self.meta(grad)})
                        return grad
                    output.register_hook(output_grad)
            self.path_hooks.append(module.register_forward_hook(observe))
        assert len(self.path_hooks) == 4, len(self.path_hooks)

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self.path_hooks:
            hook.remove()
        super().on_train_end(args, state, control, **kwargs)
        assert len(self.path_probe) == len(self.path_hooks), sorted(self.path_probe)
        arrays = {name+'::'+key: value for name, values in self.path_probe.items()
                  for key, value in values.items()}
        out = self.root/'dora-gradient-path-step0.npz'
        assert not out.exists()
        np.savez(out, **arrays)
        (self.root/'dora-gradient-path.json').write_text(
            json.dumps({'targets': sorted(self.path_probe),
                        'arrays': {name: sorted(values) for name, values in self.path_probe.items()}},
                       indent=2)+'\n')

assert 'swift_dora_gradient_path' not in callbacks_map
callbacks_map['swift_dora_gradient_path'] = SwiftDoRAGradientPathAudit

class SwiftDoRAInternalGradientPathAudit(SwiftDoRAGradientPathAudit):
    """Capture low-rank and magnitude submodule boundaries for one diagnostic step."""
    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        self.internal_probe = {}
        self.internal_calls = {}
        self.internal_hooks = []

        def snapshot(x):
            value=x.detach().cpu().numpy().copy()
            assert np.isfinite(value).all()
            return value

        for name, module in self.model.named_modules():
            if not name.endswith(('.lora_A.default', '.lora_B.default', '.lora_magnitude_vector.default')):
                continue
            self.internal_calls[name] = 0

            def observe(mod, inputs, output, name=name):
                call = self.internal_calls[name]
                self.internal_calls[name] = call + 1
                key = f'{name}::call{call}'
                assert key not in self.internal_probe, key
                assert inputs and hasattr(inputs[0], 'detach'), (name, type(inputs))
                assert hasattr(output, 'detach'), (name, type(output))
                self.internal_probe[key] = {'input': snapshot(inputs[0]), 'output': snapshot(output)}
                self.record('dora-internal-forward', self.trainer.state.global_step,
                            {key+'.input': self.meta(inputs[0]), key+'.output': self.meta(output)})
                if inputs[0].requires_grad:
                    def input_grad(grad, key=key):
                        self.internal_probe[key]['input_grad'] = snapshot(grad)
                        self.record('dora-internal-input-gradient', self.trainer.state.global_step,
                                    {key+'.input_grad': self.meta(grad)})
                        return grad
                    inputs[0].register_hook(input_grad)
                if output.requires_grad:
                    def output_grad(grad, key=key):
                        self.internal_probe[key]['output_grad'] = snapshot(grad)
                        self.record('dora-internal-output-gradient', self.trainer.state.global_step,
                                    {key+'.output_grad': self.meta(grad)})
                        return grad
                    output.register_hook(output_grad)

            self.internal_hooks.append(module.register_forward_hook(observe))
        assert len(self.internal_hooks) == 12, len(self.internal_hooks)

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self.internal_hooks:
            hook.remove()
        super().on_train_end(args, state, control, **kwargs)
        for name, count in self.internal_calls.items():
            expected = 1 if name.endswith('.lora_magnitude_vector.default') else 2
            assert count == expected, (name, count, expected)
        arrays = {key+'::'+field: value for key, values in self.internal_probe.items()
                  for field, value in values.items()}
        out = self.root/'dora-internal-gradient-path-step0.npz'
        assert not out.exists(), out
        np.savez(out, **arrays)
        (self.root/'dora-internal-gradient-path.json').write_text(
            json.dumps({'calls': self.internal_calls,
                        'arrays': {name: sorted(values) for name, values in self.internal_probe.items()}},
                       indent=2)+'\n')

assert 'swift_dora_internal_gradient_path' not in callbacks_map
callbacks_map['swift_dora_internal_gradient_path'] = SwiftDoRAInternalGradientPathAudit

class SwiftDoRAPreclipGradientAudit(SwiftDoRAAudit):
    """Capture parameter gradients at autograd hooks before Trainer global clipping."""
    def on_train_begin(self, args, state, control, **kwargs):
        super().on_train_begin(args, state, control, **kwargs)
        self.preclip_gradients = {}
        self.preclip_hooks = []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            def capture(grad, name=name):
                step = int(self.trainer.state.global_step)
                current = self.preclip_gradients.setdefault(step, {})
                assert name not in current, (step, name)
                value = grad.detach().cpu().numpy().copy()
                assert np.isfinite(value).all(), (step, name)
                current[name] = value
                return grad
            self.preclip_hooks.append(parameter.register_hook(capture))
        assert len(self.preclip_hooks) == len(self.names), (len(self.preclip_hooks), len(self.names))

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self.preclip_hooks:
            hook.remove()
        super().on_train_end(args, state, control, **kwargs)
        assert self.preclip_gradients, "no preclip gradients recorded"
        for step, gradients in sorted(self.preclip_gradients.items()):
            assert set(gradients) == set(self.names), (step, set(self.names) - set(gradients))
            path = self.root / f"preclip-gradient-step{step}.npz"
            assert not path.exists(), path
            np.savez(path, **gradients)

assert 'swift_dora_preclip_gradient' not in callbacks_map
callbacks_map['swift_dora_preclip_gradient'] = SwiftDoRAPreclipGradientAudit
