"""Matched CPU profiles of five Swift algorithm UPDATE CORES, not end-to-end trainers.

Run one backend/algorithm per fresh process. GRPO/PPO use a fixed rollout batch;
generation, reward evaluation, tokenization and distributed execution are excluded.
Original Swift loss methods and the original TRL PPO update loss are executed from
the pinned source AST. No trainer/loss assertions or equations are rewritten.
"""
import argparse
import ast
import collections
import copy
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import textwrap
import time
import types
import __future__


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def original_method(path, cls, name, namespace, refs):
    """Compile the complete original method, preserving its body and branch tests."""
    source = pathlib.Path(path).read_text()
    tree = ast.parse(source)
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert not node.decorator_list
    refs.append(dict(path=str(path), sha256=sha(path), symbol=cls+'.'+name,
                     first_line=node.lineno, last_line=node.end_lineno,
                     body_sha256=hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()))
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec',
                 flags=__future__.annotations.compiler_flag), namespace)
    return namespace[name]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--backend', choices=['jittor', 'torch'], required=True)
    ap.add_argument('--algorithm', choices=['lora', 'dpo', 'grpo', 'ppo', 'gkd'], required=True)
    ap.add_argument('--swift-source', type=pathlib.Path, required=True)
    ap.add_argument('--output', type=pathlib.Path, required=True)
    ap.add_argument('--warmup', type=int, default=2)
    ap.add_argument('--steps', type=int, default=3)
    a = ap.parse_args()
    assert a.warmup >= 1 and a.steps >= 1
    a.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Model
    assert importlib.metadata.version('transformers') == '5.4.0'
    assert importlib.metadata.version('peft') == '0.18.1'
    assert importlib.metadata.version('trl') == '0.26.2'
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert torch.get_num_threads() == 4 and not torch.cuda.is_available()
    jt = None
    if a.backend == 'jittor':
        import jittor as jt
        from jittor.compat.shim import activation_status, namespace_owner
        assert namespace_owner(torch) is jt and activation_status(jt).active
        assert isinstance(torch.zeros(1), jt.Var)
        assert int(jt.core.backend_fallback_count()) == 0
    else:
        assert torch.Tensor.__module__ == 'torch'
    config = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128, attention_dropout=0.0,
                         tie_word_embeddings=False, use_cache=False,
                         bos_token_id=1, eos_token_id=2, pad_token_id=0)
    config._attn_implementation = 'eager'
    policy = Qwen2ForCausalLM(config).float().train()
    if a.algorithm == 'lora':
        from peft import LoraConfig, get_peft_model
        policy = get_peft_model(policy, LoraConfig(r=8, lora_alpha=16, lora_dropout=0,
                                target_modules=['q_proj', 'v_proj'], task_type='CAUSAL_LM'))
    teacher = None
    if a.algorithm in ('dpo', 'gkd'):
        teacher = Qwen2ForCausalLM(copy.deepcopy(config)).float().eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
    value = None
    if a.algorithm == 'ppo':
        class Value(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = Qwen2Model(copy.deepcopy(config))
                self.score = torch.nn.Linear(config.hidden_size, 1, bias=False)
            def forward(self, input_ids):
                return self.score(self.backbone(input_ids=input_ids, use_cache=False).last_hidden_state)
        value = Value().float().train()
    initial = []
    def initialize(model, seed):
        h = hashlib.sha256()
        with torch.no_grad():
            for name, p in sorted(model.named_parameters()):
                rng = np.random.default_rng(seed + int(hashlib.sha256(name.encode()).hexdigest()[:8], 16))
                data = (np.ones(tuple(p.shape), dtype=np.float32) if name.endswith('norm.weight')
                        else np.zeros(tuple(p.shape), dtype=np.float32) if 'lora_B' in name
                        else rng.normal(0, .02, tuple(p.shape)).astype(np.float32))
                p.copy_(torch.from_numpy(data))
                h.update(name.encode()+str(tuple(p.shape)).encode()+data.tobytes())
        initial.append(h.hexdigest())
    initialize(policy, 42)
    if teacher is not None:
        initialize(teacher, 43)
    if value is not None:
        initialize(value, 44)
    params = [p for model in (policy, value) if model is not None
              for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=.001)
    ids_np = np.random.default_rng(12345).integers(3, 512, size=(4, 32), dtype=np.int64)
    # Shared prompt; rows 0/2 and 1/3 are the two DPO preference pairs.
    # GRPO groups are rows 0/1 and 2/3, each with +/-1 fixed advantages.
    ids_np[1:, :16] = ids_np[0, :16]
    ids = torch.tensor(ids_np, dtype=torch.long)
    labels = ids.clone()
    labels[:, :16] = -100
    target = ids[:, 1:]
    mask = labels[:, 1:] != -100
    refs = []
    ns = dict(torch=torch, F=F)
    root = a.swift_source/'swift/rlhf_trainers'
    dpo = grpo = gkd = ppo_code = None
    if a.algorithm == 'dpo':
        dpo = original_method(root/'dpo_trainer.py', 'DPOTrainer', 'dpo_loss', ns, refs)
        dpo_self = types.SimpleNamespace(accelerator=types.SimpleNamespace(device=torch.device('cpu')),
                         reference_free=False, f_divergence_type='reverse_kl', beta=.1, label_smoothing=0.)
    if a.algorithm == 'grpo':
        ns.update(nanmin=lambda x:x.min(), nanmax=lambda x:x.max())
        grpo = original_method(root/'grpo_trainer.py', 'GRPOTrainer', '_compute_loss_and_metrics', ns, refs)
    if a.algorithm == 'gkd':
        path = root/'gkd_loss.py'
        spec = importlib.util.spec_from_file_location('profile_original_gkd_loss', path)
        gkd = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = gkd
        spec.loader.exec_module(gkd)
        refs.append(dict(path=str(path), sha256=sha(path), symbol='gkd_loss (complete original module)'))
    if a.algorithm == 'ppo':
        # Swift PPO inherits this exact TRL update body. Select whole statements
        # from vpredclipped through loss; equations/masking stay unchanged.
        trl_path = pathlib.Path(importlib.metadata.distribution('trl').locate_file('trl/experimental/ppo/ppo_trainer.py'))
        source = trl_path.read_text()
        tree = ast.parse(source)
        blocks = [n for n in ast.walk(tree) if isinstance(n, ast.With)
                  and any(isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'vpredclipped'
                                                         for t in x.targets) for x in n.body)]
        assert len(blocks) == 1
        body = blocks[0].body
        start = next(i for i,n in enumerate(body) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'vpredclipped' for t in n.targets))
        stop = next(i for i,n in enumerate(body) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'loss' for t in n.targets))
        nodes = body[start:stop+1]
        ppo_code = compile(ast.Module(body=nodes, type_ignores=[]), str(trl_path), 'exec')
        refs.append(dict(path=str(trl_path), sha256=sha(trl_path), symbol='PPOTrainer.train update loss',
                         first_line=nodes[0].lineno, last_line=nodes[-1].end_lineno,
                         body_sha256=hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest()))
    def per_token(logits):
        return F.log_softmax(logits[:, :-1], dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    # Fixed rollout/reference state is built outside every timing/profile region.
    # Both backends get identical ids, weight arrays, group advantages and masks.
    with torch.no_grad():
        old = per_token(policy(input_ids=ids, use_cache=False).logits).detach()
        ref = per_token(teacher(input_ids=ids, use_cache=False).logits).detach() if teacher is not None else old.clone()
        old_values = value(ids)[:, :-1].squeeze(-1).detach() if value is not None else None
    advantages = torch.tensor([1., -1., 1., -1.]).unsqueeze(-1).expand_as(old)
    returns = advantages + old_values if value is not None else None
    if a.algorithm == 'grpo':
        grpo_batch = types.SimpleNamespace(completion_mask=mask, truncated_mask=None,
                    ref_per_token_logps=ref, advantages=advantages, old_per_token_logps=old,
                    rollout_per_token_logps=None, teacher_per_token_logps=None)
        grpo_self = types.SimpleNamespace(model=policy, compute_entropy=False, overlong_filter=False,
                    beta=.04, kl_in_reward=False, rollout_importance_sampling_mode=None,
                    log_rollout_offpolicy_metrics=False, disable_rollout_importance_sampling=True,
                    importance_sampling_level='token', _has_teacher=False, loss_type='grpo',
                    epsilon_low=.2, epsilon_high=.2, args=types.SimpleNamespace(delta=None),
                    off_policy_sequence_mask_delta=None, sdar_loss_coef=0., chord_sft_iterator=None,
                    accelerator=types.SimpleNamespace(gather_for_metrics=lambda x:x))
        grpo_self._get_per_token_logps_and_entropies = lambda model, inputs, batch, compute_entropy: (
            per_token(model(input_ids=ids,use_cache=False).logits), None)
    def update():
        optimizer.zero_grad(set_to_none=True)
        if a.algorithm == 'lora':
            loss = policy(input_ids=ids, labels=labels, use_cache=False).loss
        elif a.algorithm == 'dpo':
            logps = (per_token(policy(input_ids=ids,use_cache=False).logits)*mask).sum(-1)
            with torch.no_grad():
                ref_logps = (per_token(teacher(input_ids=ids,use_cache=False).logits)*mask).sum(-1)
            loss = dpo(dpo_self, logps[:2], logps[2:], ref_logps[:2], ref_logps[2:])[0].mean()
        elif a.algorithm == 'grpo':
            loss, _ = grpo(grpo_self, policy, {}, grpo_batch)
        elif a.algorithm == 'gkd':
            logits = policy(input_ids=ids,use_cache=False).logits
            with torch.no_grad():
                t_logits = teacher(input_ids=ids,use_cache=False).logits
            shifted = torch.roll(labels, -1, 1)
            total, valid = gkd.gkd_loss(logits, gkd.TeacherOutput(full_logits=t_logits,labels=shifted),
                                       shifted, beta=.5, temperature=1.)
            loss = total/valid
        else:
            new_logprobs = per_token(policy(input_ids=ids,use_cache=False).logits)
            vpred = value(ids)[:, :-1].squeeze(-1)
            env = dict(torch=torch, vpred=vpred, mb_values=old_values, mb_return=returns,
                       new_logprobs=new_logprobs, mb_logprobs=old, mb_advantage=advantages,
                       args=types.SimpleNamespace(cliprange=.2,cliprange_value=.2,vf_coef=.1),
                       padding_mask=~mask, padding_mask_p1=~mask, micro_batch_inds=slice(None),
                       masked_mean=lambda x,m:(x*m).sum()/m.sum())
            exec(ppo_code, env)
            loss = env['loss']
        loss.backward()
        optimizer.step()
        if jt is not None:
            jt.sync_all(True)
        return loss
    warmup = []
    for _ in range(a.warmup):
        start = time.perf_counter_ns();loss = update();warmup.append(time.perf_counter_ns()-start)
        assert np.isfinite(float(loss.detach().item()))
    # Warm measurements without an active profiler give a separately labelled
    # timing comparison; profiles have different instrumentation overhead.
    times = []
    losses = []
    for _ in range(a.steps):
        start = time.perf_counter_ns();loss = update();times.append(time.perf_counter_ns()-start)
        losses.append(float(loss.detach().item()))
    if jt is not None:
        with jt.profile(device=False, memory=True, python=True, shapes=True, sync=True, nvml=False) as prof:
            profile_loss = update()
        prof.export_chrome_trace(str(a.output/'trace.json'))
        (a.output/'profile.txt').write_text(prof.summary(row_limit=30)+'\n'+prof.table(sort_by='host_time',row_limit=30))
        rows = [dict(name=r.name,calls=r.calls,host_ns=r.host_ns,wait_ns=r.wait_ns,
                     device_ns=r.device_ns,shapes=r.shapes,top_site=r.top_site)
                for r in sorted(prof.op_stats(),key=lambda r:r.host_ns,reverse=True)]
        detail = dict(wall_ns=prof.wall_ns, host=prof.host, device=prof.device,
                      device_note=prof.device_note, top_ops=rows[:30], summary=prof.summary(row_limit=10))
        assert int(jt.core.backend_fallback_count()) == 0
    else:
        start = time.perf_counter_ns()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],record_shapes=True,
                                    profile_memory=True,with_stack=False) as prof:
            profile_loss = update()
        profile_wall = time.perf_counter_ns()-start
        prof.export_chrome_trace(str(a.output/'trace.json'))
        table=prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=30)
        (a.output/'profile.txt').write_text(table)
        rows=[dict(name=r.key,calls=r.count,self_cpu_time_us=r.self_cpu_time_total,cpu_time_us=r.cpu_time_total)
              for r in sorted(prof.key_averages(),key=lambda r:r.self_cpu_time_total,reverse=True)]
        detail=dict(context_wall_ns=profile_wall,top_ops=rows[:30],self_cpu_total_us=sum(r['self_cpu_time_us'] for r in rows))
    assert all(np.isfinite(x) for x in losses) and np.isfinite(float(profile_loss.detach().item()))
    grad_total=sum(float(p.grad.detach().abs().sum().item()) for p in params if p.grad is not None)
    assert grad_total > 0 and np.isfinite(grad_total)
    native_dso=[line.strip() for line in pathlib.Path('/proc/self/maps').read_text().splitlines()
                if '/torch/lib/' in line and '.so' in line]
    assert (len(native_dso)==0) == (a.backend=='jittor'),native_dso
    git=lambda p:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip()
    result=dict(backend=a.backend,algorithm=a.algorithm,scope='fixed_batch_update_core_not_end_to_end_trainer',
                config=config.to_dict(),batch_shape=list(ids_np.shape),dtype='float32',device='cpu',
                threads=torch.get_num_threads(),affinity=sorted(os.sched_getaffinity(0)),warmup_steps=a.warmup,
                unprofiled_steps=a.steps,profiled_steps=1,initial_weights_sha256=initial,
                prompt_tokens=16,completion_tokens=16,dpo_chosen_rejected_pairs=[[0,2],[1,3]],
                grpo_groups=[[0,1],[2,3]],optimizer=dict(name='SGD',lr=.001,momentum=0),
                initialization='synthetic NumPy seeded arrays; RMSNorm ones; LoRA B zero',
                input_sha256=hashlib.sha256(ids_np.tobytes()).hexdigest(),losses=losses,
                profile_loss=float(profile_loss.detach().item()),gradient_abs_sum=grad_total,
                warmup_ns=warmup,unprofiled_ns=times,median_unprofiled_ns=statistics.median(times),
                trainable_parameters=sum(p.numel() for p in params),profile=detail,original_loss_sources=refs,
                environment=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),
                    machine=platform.machine(),torch_file=torch.__file__,torch_version=torch.__version__,
                    jittor_file=None if jt is None else jt.__file__,native_torch_dso_count=len(native_dso),
                    swift_source_head=git(a.swift_source),packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    (a.output/'result.json').write_text(json.dumps(result,indent=2,default=str)+'\n')
    print(json.dumps(dict(backend=a.backend,algorithm=a.algorithm,median_ms=statistics.median(times)/1e6,
                         loss=losses[-1],grad_abs_sum=grad_total,output=str(a.output))))


if __name__ == '__main__':
    main()
