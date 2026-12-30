"""Time real Swift SFT Trainer optimizer steps on fixed local inputs.

This is a single-process timing tool, not a numerical oracle or production score.
LoRA SFT uses Swift's Trainer strategy; it is distinct from swift.tuners.LoRAConfig.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from upstream_inventory import ROOT, check, inventory

def positive(value):
    value=int(value)
    if value<=0:raise argparse.ArgumentTypeError('must be positive')
    return value

def external_new(path):
    path=Path(path).resolve()
    if path.exists() or path==ROOT or ROOT in path.parents:raise ValueError('Use a new output outside the repository')
    return path


def _state_tensors(model):
    # The same object may have several names. No name may identify two entries.
    values = {}
    for entries in (model.named_parameters(), model.named_buffers()):
        for name, tensor in entries:
            if name in values:
                raise ValueError('Ambiguous state names: ' + name)
            values[name] = tensor
    return values


def transfer_state(model, torch, path):
    import numpy as np

    values = _state_tensors(model)
    with np.load(path,allow_pickle=False) as arrays:
        if set(arrays.files)!=set(values):raise ValueError('Initial state must include all parameters AND buffers, including frozen backbone')
        with torch.no_grad():
            for name,tensor in values.items():
                array=arrays[name]
                if tuple(array.shape)!=tuple(tensor.shape) or not np.isfinite(array).all():raise ValueError('Invalid initial state '+name)
                tensor.copy_(torch.as_tensor(array,device=tensor.device,dtype=tensor.dtype))

def snapshot(model,torch,jt,device):
    from runtime_context import synchronize
    from device_runtime import tensor_device
    synchronize(torch,jt,device)
    values = _state_tensors(model)
    expected = tensor_device(device)
    if not values or any(str(value.device).split(':')[0] != expected for value in values.values()):
        raise RuntimeError('Model placement differs from requested device')
    return {name: value.detach().cpu().numpy().copy() for name, value in values.items()}


def state_hashes(arrays):
    return {name:hashlib.sha256(value.tobytes()).hexdigest() for name,value in arrays.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    p.add_argument('--device', choices=('cpu', 'cuda', 'ascend'), default='cpu')
    p.add_argument('--task',choices=('full-sft','lora-sft'),default='full-sft')
    p.add_argument('--model',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--batch',type=positive,default=1);p.add_argument('--max-length',type=positive,default=128)
    p.add_argument('--warmup',type=positive,default=1);p.add_argument('--iterations',type=positive,default=3)
    p.add_argument('--seed',type=int,default=7);p.add_argument('--output',type=Path,required=True)
    state=p.add_mutually_exclusive_group(required=True)
    state.add_argument('--write-initial-state',type=Path,help='Oracle only: persist all initial parameters and buffers')
    state.add_argument('--initial-state',type=Path,help='Load the exact oracle initial state, including frozen backbone')
    a=p.parse_args();output=external_new(a.output);work=external_new(output.with_suffix('.work'))
    if not a.model.is_dir() or not a.dataset.is_file():p.error('A local model directory and local JSONL dataset are required')
    if a.write_initial_state and a.backend!='torch':p.error('Initial state must be produced by the independent native Torch oracle')
    if a.write_initial_state:external_new(a.write_initial_state)
    if a.initial_state and not a.initial_state.is_file():p.error('Initial-state archive is missing')
    lock=check();os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',MODELSCOPE_OFFLINE='1',WANDB_DISABLED='true')
    from runtime_context import runtime,synchronize
    import numpy as np
    with runtime(a.backend,a.device,'ms-swift',lock['version']) as (torch,jt,identity):
        from transformers import TrainerCallback
        from swift import SftArguments
        from swift.pipelines.train.sft import SwiftSft
        durations=[];initial={};final={};steps=[];trainable=[]
        class Timing(TrainerCallback):
            def on_train_begin(self,args,state,control,model=None,**kwargs):
                if a.initial_state:transfer_state(model,torch,a.initial_state)
                initial.update(snapshot(model,torch,jt,a.device))
                trainable.extend(name for name,param in model.named_parameters() if param.requires_grad)
                if not trainable:raise RuntimeError('No trainable parameters')
                if a.write_initial_state:
                    a.write_initial_state.parent.mkdir(parents=True,exist_ok=True)
                    with a.write_initial_state.open('xb') as handle:np.savez(handle,**initial)
            def on_step_begin(self,args,state,control,**kwargs):
                synchronize(torch,jt,a.device);self.started=time.perf_counter()
            def on_step_end(self,args,state,control,**kwargs):
                synchronize(torch,jt,a.device);elapsed=time.perf_counter()-self.started
                steps.append(int(state.global_step))
                if state.global_step>a.warmup:durations.append(elapsed)
            def on_train_end(self,args,state,control,model=None,**kwargs):
                final.update(snapshot(model,torch,jt,a.device))
        class ObservedSft(SwiftSft):
            def train(self,trainer):
                trainer.add_callback(Timing())
                identity['trainer_class']=type(trainer).__module__+'.'+type(trainer).__name__
                return super().train(trainer)
        arguments=SftArguments(model=str(a.model.resolve()),model_type='llama',template='llama',dataset=[str(a.dataset.resolve())],
            split_dataset_ratio=0.,use_hf=True,output_dir=str(work),add_version=False,tuner_type='full' if a.task=='full-sft' else 'lora',
            torch_dtype='float32',use_cpu=a.device=='cpu',bf16=False,fp16=False,per_device_train_batch_size=a.batch,
            gradient_accumulation_steps=1,max_steps=a.warmup+a.iterations,max_length=a.max_length,learning_rate=.001,
            weight_decay=0.,optim='sgd',lr_scheduler_type='constant',warmup_steps=0,max_grad_norm=0.,gradient_checkpointing=False,
            dataset_shuffle=False,train_dataloader_shuffle=False,dataloader_num_workers=0,dataloader_pin_memory=False,dataset_num_proc=1,
            logging_steps=1,disable_tqdm=True,report_to=[],save_strategy='no',eval_strategy='no',check_model=False,use_logits_to_keep=False,
            tf32=False,seed=a.seed,data_seed=a.seed)
        ObservedSft(arguments).main()
        expected_steps=list(range(1,a.warmup+a.iterations+1))
        if steps!=expected_steps or len(durations)!=a.iterations:raise RuntimeError('Real Trainer optimizer steps were not completed')
        if set(initial)!=set(final) or any(not np.isfinite(v).all() for v in final.values()):raise RuntimeError('Invalid final model state')
        updated=[name for name in trainable if not np.array_equal(initial[name],final[name])]
        if not updated:raise RuntimeError('Training produced no parameter updates')
        report=dict(kind='trainer-benchmark',task=a.task,seed=a.seed,batch=a.batch,max_length=a.max_length,
                    warmup=a.warmup,iterations=a.iterations,optimizer_steps=steps,seconds=durations,
                    median_seconds=statistics.median(durations),input_examples_per_second=a.batch/statistics.median(durations),
                    updated_parameters=updated,initial_parameter_hashes=state_hashes(initial),
                    model_files_sha256=inventory(a.model),dataset_sha256=hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
                    upstream_commit=lock['commit'],acceptance='Timing of real FP32 tiny/local-model Trainer steps; no numerical parity or production-performance acceptance.')
    report.update(identity);output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:json.dump(report,handle,indent=2);handle.write('\n')
    print('Completed',a.iterations,'measured optimizer steps; median seconds',report['median_seconds'])
if __name__=='__main__':main()
