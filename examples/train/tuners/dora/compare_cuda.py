import json, math
from pathlib import Path
import numpy as np
import os
S=Path(os.environ['CUDA15_ROOT'])
oracle_run=S/'native'
candidate_run=S/'candidate'
def root(side): return oracle_run if side == 'native' else candidate_run
lock=Path(os.environ['CUDA15_INITIAL_STATE'])
out=S/'comparison.txt'
lines=[]
def arrs(path):
 with np.load(path,allow_pickle=False) as z:return {k:np.array(z[k]) for k in z.files}
def compare_file(kind, step, exact=False):
 rel=f'{kind}-step{step}.npz'
 a=arrs(oracle_run/'evidence/rank0'/rel);b=arrs(candidate_run/'evidence/rank0'/rel)
 if set(a)!=set(b):raise AssertionError(f'{rel} key mismatch oracle-only={sorted(set(a)-set(b))} candidate-only={sorted(set(b)-set(a))}')
 worst=0.0; rms_num=0.0; count=0
 for k in sorted(a):
  x,y=a[k],b[k]
  if x.shape!=y.shape or x.dtype!=y.dtype:raise AssertionError(f'{rel}:{k} metadata mismatch {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
  if not np.isfinite(x).all() or not np.isfinite(y).all():raise AssertionError(f'{rel}:{k} nonfinite')
  if exact or x.dtype.kind in 'biu':
   if not np.array_equal(x,y):raise AssertionError(f'{rel}:{k} exact value mismatch')
  elif x.size:
   d=x.astype(np.float64)-y.astype(np.float64)
   worst=max(worst,float(np.max(np.abs(d))))
   rms_num+=float(np.sum(d*d));count+=d.size
 lines.append(f'{rel}: keys={len(a)} structure/shape/dtype/finite=PASS'+(' exact=PASS' if exact else f' cross_runtime_max_abs={worst:.9g} rmse={(math.sqrt(rms_num/count) if count else 0):.9g} diagnostic_only'))
 return a,b
def compare_optimizer_state(step):
 rel=f'optimizer-values-step{step}.npz'
 roots=(oracle_run,candidate_run)
 arrays=[arrs(root/'evidence/rank0'/rel) for root in roots]
 scalars=[json.loads((root/'evidence/rank0'/f'optimizer-scalars-step{step}.json').read_text()) for root in roots]
 states=[]
 for values,metadata in zip(arrays,scalars):
  merged=dict(metadata)
  for key,value in values.items():
   if key in merged:raise AssertionError(f'{rel}:{key} duplicated across optimizer artifacts')
   merged[key]=value
  states.append(merged)
 a,b=states
 if set(a)!=set(b):raise AssertionError(f'{rel} semantic optimizer key mismatch native-only={sorted(set(a)-set(b))} candidate-only={sorted(set(b)-set(a))}')
 worst=0.0; rms_num=0.0; count=0; step_representations=set()
 for key in sorted(a):
  x,y=a[key],b[key]
  if key.endswith('::step'):
   def scalar(value):
    if isinstance(value,np.ndarray):
     if value.shape!=():raise AssertionError(f'{rel}:{key} step tensor must be scalar, got {value.shape}')
     return float(value.item()),f'tensor[{value.dtype}]'
    if isinstance(value,(int,float)) and math.isfinite(float(value)):
     return float(value),f'json[{type(value).__name__}]'
    raise AssertionError(f'{rel}:{key} unsupported step representation: {type(value)}')
   sx,rx=scalar(x); sy,ry=scalar(y)
   if sx!=sy:raise AssertionError(f'{rel}:{key} optimizer step differs: {sx} vs {sy}')
   step_representations.add(f'{rx} vs {ry}')
   continue
  if not isinstance(x,np.ndarray) or not isinstance(y,np.ndarray):raise AssertionError(f'{rel}:{key} unexpected non-array optimizer value')
  if x.shape!=y.shape or x.dtype!=y.dtype:raise AssertionError(f'{rel}:{key} metadata mismatch {x.shape}/{x.dtype} vs {y.shape}/{y.dtype}')
  if not np.isfinite(x).all() or not np.isfinite(y).all():raise AssertionError(f'{rel}:{key} nonfinite')
  if x.size:
   d=x.astype(np.float64)-y.astype(np.float64)
   worst=max(worst,float(np.max(np.abs(d))))
   rms_num+=float(np.sum(d*d));count+=d.size
 lines.append(f'{rel}: semantic_keys={len(a)} moment_arrays=PASS optimizer_step_exact=PASS representations={sorted(step_representations)} cross_runtime_max_abs={worst:.9g} rmse={(math.sqrt(rms_num/count) if count else 0):.9g} diagnostic_only')
# Starting trainable state must match the immutable earlier lock, both runtimes.
a,_=compare_file('initial',0,exact=True)
locked=arrs(lock)
if set(a)!=set(locked):raise AssertionError('initial state keys differ from immutable lock')
for k in a:
 if a[k].shape!=locked[k].shape or a[k].dtype!=locked[k].dtype or not np.array_equal(a[k],locked[k]):raise AssertionError(f'initial state does not match lock: {k}')
lines.append('initial_trainable_state_vs_immutable_lock=EXACT_PASS')
compare_file('frozen-initial',0,exact=True)
# Same concrete batch, labels and masks on each runtime for every locked step.
for step in range(8):compare_file('batch',step,exact=True)
# Per-step state and gradients: structures are required; float value deltas diagnose only.
for kind in ('preclip-gradient','gradient','pre','post'):
 for step in range(8):compare_file(kind,step,exact=False)
for step in range(8):compare_optimizer_state(step)
# Per-step materialized output values.
for step in range(8):compare_file('forward-values',step,exact=False)
compare_file('final',8,exact=False)
compare_file('frozen-final',8,exact=False)
# Prelocked convergence: mean(first 3) > mean(last 3) for each runtime independently.
for side in ('native','candidate'):
 logs=[json.loads(x) for x in (root(side)/'output/logging.jsonl').read_text().splitlines() if x.strip()]
 losses=[float(x['loss']) for x in logs if 'loss' in x and 'global_step/max_steps' in x]
 if len(losses)!=8 or not np.isfinite(losses).all():raise AssertionError(f'{side} expected 8 finite step losses, got {losses}')
 first=float(np.mean(losses[:3]));last=float(np.mean(losses[-3:]))
 if not last<first:raise AssertionError(f'{side} loss did not descend: first3={first} last3={last}')
 lines.append(f'{side} losses={losses} first3_mean={first:.10g} last3_mean={last:.10g} convergence=PASS')
# Check actual runtime identity, fallback and device residency for each observed tensor.
for side in ('native','candidate'):
 ev=json.loads((root(side)/'evidence/rank0/events.json').read_text())
 ctx=next(x for x in ev if x.get('event')=='runtime-context')
 if side=='native':
  if ctx.get('runtime')!='torch' or ctx.get('provider')!='cuda' or not ctx.get('cuda_available'):raise AssertionError(f'oracle identity invalid: {ctx}')
 else:
  if ctx.get('runtime')!='jittor-shim' or ctx.get('provider')!='cuda' or not ctx.get('cuda_available') or ctx.get('fallback_policy')!='error':raise AssertionError(f'candidate strict runtime invalid: {ctx}')
  fallback=next(x for x in ev if x.get('event')=='fallback')
  if fallback.get('delta')!=0:raise AssertionError(f'candidate training fallback delta != 0: {fallback}')
  guard=json.loads((candidate_run/'evidence/fallback-guard.json').read_text())
  if guard.get('policy')!='error' or guard.get('fallback_delta')!=0 or guard.get('status')!='completed':raise AssertionError(f'candidate full-cli fallback guard invalid: {guard}')
 dev=json.loads((root(side)/'evidence/rank0/devices.json').read_text())
 required={'parameters-initial','parameters-final','compute-input','compute-output','forward-output','trainable-parameters','gradients','optimizer-state'}
 seen={k:set() for k in required}
 for e in dev:
  kind=e.get('kind')
  if kind not in required:continue
  tensors=e.get('tensors',{})
  if not tensors:raise AssertionError(f'{side} empty device event: {e}')
  for name,meta in tensors.items():
   if meta.get('device')!='cuda:0':raise AssertionError(f'{side} tensor not resident on cuda:0: {kind} {name} {meta}')
  if 'step' in e:seen[kind].add(int(e['step']))
 for kind in required:
  expected={0} if kind == 'parameters-initial' else ({8} if kind == 'parameters-final' else set(range(8)))
  if not expected<=seen[kind]:raise AssertionError(f'{side} missing CUDA residency events {kind}: expected {expected}, saw {seen[kind]}')
 lines.append(f'{side} identity/device events=PASS required={sorted(required)}')
# Explicitly assert public CLI run, checkpoint creation, and all 8 captured samples.
for side in ('native','candidate'):
 if not (root(side)/'output/checkpoint-8/trainer_state.json').is_file():raise AssertionError(f'{side} public CLI did not save checkpoint-8')
 for step in range(8):
  if not (root(side)/'evidence/rank0'/f'batch-step{step}.npz').is_file():raise AssertionError(f'{side} missing batch {step}')
  if not (root(side)/'evidence/rank0'/f'forward-values-step{step}.npz').is_file():raise AssertionError(f'{side} missing forward output {step}')
lines.append('CUDA_PUBLIC_SFT_EIGHT_STEP_AUDIT_PASS')
out.write_text('\n'.join(lines)+'\n')
print('\n'.join(lines))
