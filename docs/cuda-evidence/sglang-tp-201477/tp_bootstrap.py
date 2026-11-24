"""Use Jittor's native NCCL and c10d store for the official SGLang TP run."""
from collections import defaultdict
from datetime import timedelta
from functools import lru_cache, wraps
from inspect import signature
import pickle
import os
from pathlib import Path

from demo_bootstrap import activate, _register_dense_sglang
import torch

_barrier_index = defaultdict(int)

@lru_cache(maxsize=1)
def _control_store():
    return torch.distributed.FileStore(
        os.environ["SGLANG_TP_CONTROL_STORE"], torch.distributed.get_world_size(),
        timeout=timedelta(seconds=120))


def monitored_barrier(group=None, timeout=None, wait_all_ranks=False):
    dist = torch.distributed
    ranks = tuple(dist.get_process_group_ranks(group))
    rank = dist.get_rank()
    if rank not in ranks or len(ranks) <= 1:
        return
    store = _control_store()
    sequence = _barrier_index[ranks]
    _barrier_index[ranks] += 1
    prefix = "sglang/model-loaded/" + ",".join(map(str, ranks)) + f"/{sequence}/"
    store.set(prefix + str(rank), b"ready")
    try:
        store.wait([prefix + str(peer) for peer in ranks],
                   timeout if timeout is not None else timedelta(minutes=10))
    except TimeoutError as error:
        raise RuntimeError(f"SGLang TP loading barrier did not complete for ranks {ranks}") from error


def enable_tp():
    activate()
    torch.distributed.monitored_barrier = monitored_barrier
    _register_dense_sglang()

    from swift.infer_engine.sglang_engine import SglangEngine

    prepare = SglangEngine._prepare_server_args

    @wraps(prepare)
    def prepare_tp_attention(engine, kwargs):
        engine.disable_cuda_graph = True
        configured = dict(kwargs or {})
        configured.setdefault("attention_backend", "triton")
        return prepare(engine, configured)

    SglangEngine._prepare_server_args = prepare_tp_attention

    from sglang.srt.distributed import parallel_state
    from sglang.srt.managers import scheduler, tp_worker
    from sglang.srt.model_executor import model_runner

    local_gpu_memory = model_runner.get_available_gpu_memory
    memory_exchange = 0

    @wraps(local_gpu_memory)
    def available_gpu_memory(device, gpu_id, distributed=False, empty_cache=True):
        nonlocal memory_exchange
        local = local_gpu_memory(device, gpu_id, distributed=False, empty_cache=empty_cache)
        if not distributed:
            return local
        dist = torch.distributed
        rank = dist.get_rank()
        size = dist.get_world_size()
        if memory_exchange == 0:
            expected = Path(os.environ["SGLANG_NCCL_LIBRARY"]).resolve()
            objects = {Path(line.split()[-1]).resolve()
                       for line in Path("/proc/self/maps").read_text().splitlines()
                       if "/libnccl.so" in line}
            assert objects == {expected}, (rank, objects, expected)
            print(f"SGLANG_NCCL_SINGLE_LIBRARY rank={rank} path={expected}", flush=True)
            tensor = torch.tensor([rank + 1], dtype=torch.float32, device=f"cuda:{gpu_id}")
            dist.all_reduce(tensor)
            assert tensor.item() == size * (size + 1) / 2
            print(f"SGLANG_JITTOR_NCCL_GPU_SUM_MATCH rank={rank} world={size}", flush=True)
        store = _control_store()
        prefix = f"sglang/free-memory/{memory_exchange}/"
        memory_exchange += 1
        keys = [prefix + str(peer) for peer in range(size)]
        store.set(keys[rank], repr(local).encode("ascii"))
        store.wait(keys, timedelta(seconds=60))
        return min(float(store.get(key)) for key in keys)

    model_runner.get_available_gpu_memory = available_gpu_memory
    from sglang.srt import utils

    initialize = parallel_state.GroupCoordinator.__init__
    initialize_signature = signature(initialize)

    @wraps(initialize)
    def initialize_with_jittor(group, *args, **kwargs):
        bound = initialize_signature.bind(group, *args, **kwargs)
        bound.arguments["use_pynccl"] = False
        bound.arguments["use_custom_allreduce"] = False
        bound.arguments["use_message_queue_broadcaster"] = False
        return initialize(*bound.args, **bound.kwargs)

    parallel_state.GroupCoordinator.__init__ = initialize_with_jittor

    def all_reduce(group, tensor):
        if group.world_size > 1:
            torch.distributed.all_reduce(tensor, group=group.device_group)
        return tensor

    parallel_state.GroupCoordinator.all_reduce = all_reduce

    broadcast_index = defaultdict(int)

    def broadcast_pyobj(data, rank, dist_group=None, src=0, force_cpu_device=True):
        dist = torch.distributed
        ranks = tuple(dist.get_process_group_ranks(dist_group))
        if len(ranks) == 1:
            return data
        assert len(ranks) == 2 and src in ranks
        sequence = broadcast_index[ranks]
        broadcast_index[ranks] += 1
        key = f"sglang/request/{ranks}/{sequence}"
        store = _control_store()
        if dist.get_rank() == src:
            store.set(key, pickle.dumps(data, protocol=pickle.HIGHEST_PROTOCOL))
            return data
        store.wait([key], timedelta(seconds=120))
        result = pickle.loads(store.get(key))
        store.delete_key(key)
        return result

    utils.broadcast_pyobj = broadcast_pyobj
    scheduler.broadcast_pyobj = broadcast_pyobj
    tp_worker.broadcast_pyobj = broadcast_pyobj
