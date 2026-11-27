import os
from pathlib import Path
import runpy
import torch
import jittor as jt
from jittor._runtime import forbid_backend_fallbacks
from jittor.compat.module_patcher import install_module_patches

patch = install_module_patches(expected_entry_points=('jittor_deepspeed',))
assert any(item.name == 'jittor_deepspeed' and item.status in ('loaded', 'already_loaded') for item in patch.results)
import deepspeed
from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

original_link = DeepSpeedZeroOptimizer._lazy_init_hp_params_optimizer_state
linked = []

def link_initialized_groups(self):
    if self._hp_optimizer_states_linked:
        return
    partitions = self.single_partition_of_fp32_groups
    states = [self.optimizer.state.get(partition) for partition in partitions]
    print('REACT_ZERO2_STATE_READY', [state is not None for state in states], flush=True)
    if any(state is None for state in states):
        return
    original_link(self)
    assert self._hp_optimizer_states_linked
    linked.append(self)

DeepSpeedZeroOptimizer._lazy_init_hp_params_optimizer_state = link_initialized_groups

rank = int(os.environ['LOCAL_RANK'])
assert torch.cuda.device_count() == 4
torch.cuda.set_device(rank)
print('REACT_ZERO2_RANK', rank, torch.cuda.current_device(), deepspeed.__version__, flush=True)
from jittor.autograd.checkpoint import _Rematerialize

rematerialize_grad = _Rematerialize.grad

def rematerialize_with_cache_release(self, *grad_outputs):
    free, _ = torch.cuda.mem_get_info()
    if free < 768 * 1024 * 1024:
        jt.clean()
    return rematerialize_grad(self, *grad_outputs)

_Rematerialize.grad = rematerialize_with_cache_release

initial_fallbacks = jt.core.backend_fallback_count()
with forbid_backend_fallbacks():
    runpy.run_path(str(Path(__file__).with_name('run-react-chunked-bf16.py')), run_name='__main__')
assert len(linked) == 1
for partition in linked[0].single_partition_of_fp32_groups:
    state = linked[0].optimizer.state[partition]
    assert state['step'] == 3, state['step']
fallbacks = jt.core.backend_fallback_count() - initial_fallbacks
assert fallbacks == 0, fallbacks
print('REACT_ZERO2_FALLBACKS', rank, fallbacks, flush=True)
