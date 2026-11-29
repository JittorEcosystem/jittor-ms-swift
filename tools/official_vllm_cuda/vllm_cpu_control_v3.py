"""Same-node host control groups backed by Jittor's cross-process FileStore."""

import functools
import itertools
import os
import pickle
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist

_groups = itertools.count()
_installed = False


class CpuControlGroup(dist.ProcessGroup):
    def __init__(self, ranks, timeout):
        super().__init__(ranks, "vllm-cpu-control")
        self.members = tuple(ranks)
        self.number = next(_groups)
        self.calls = itertools.count()
        self.store = dist.FileStore(
            os.path.join(os.environ["VLLM_CPU_CONTROL_DIR"], f"group-{self.number}.db"),
            len(self.members),
        )
        self.store.set_timeout(timeout or timedelta(seconds=120))

    def rank(self):
        rank = dist.get_rank()
        return self.members.index(rank) if rank in self.members else -1

    def size(self):
        return len(self.members)

    def _get_backend_name(self):
        return "gloo"

    def exchange(self, value):
        key = str(next(self.calls))
        self.store.set(f"{key}/{dist.get_rank()}", pickle.dumps(value))
        return [pickle.loads(self.store.get(f"{key}/{rank}")) for rank in self.members]


def _get_group(args, kwargs, position):
    return kwargs.get("group", args[position] if len(args) > position else None)


def _dispatch(name, position, cpu_operation):
    original = getattr(dist, name)

    @functools.wraps(original)
    def wrapped(*args, **kwargs):
        group = _get_group(args, kwargs, position)
        if isinstance(group, CpuControlGroup):
            return cpu_operation(*args, **kwargs)
        return original(*args, **kwargs)

    setattr(dist, name, wrapped)


def _broadcast_object_list(object_list, src=None, group=None, device=None, group_src=None):
    source = group_src if group_src is not None else group.members.index(src if src is not None else group.members[0])
    payload = object_list if group.rank() == source else None
    object_list[:] = group.exchange(payload)[source]


def _all_gather_object(object_list, obj, group=None):
    object_list[:] = group.exchange(obj)


def _broadcast(tensor, src=None, group=None, async_op=False, group_src=None):
    if tensor.device.type != "cpu" or async_op:
        raise NotImplementedError("CPU control broadcast requires a synchronous host tensor")
    source = group_src if group_src is not None else group.members.index(src if src is not None else group.members[0])
    value = tensor.numpy() if group.rank() == source else None
    received = group.exchange(value)[source]
    tensor.copy_(torch.from_numpy(received))


def _destroy(group=None):
    from torch.distributed.distributed_c10d import _world

    _world.pg_map.pop(group)


def _all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
    if tensor.device.type != "cpu" or op not in (dist.ReduceOp.SUM, dist.ReduceOp.MIN) or async_op:
        raise NotImplementedError("CPU control reduction requires a host tensor and synchronous SUM or MIN")
    buffers = group.exchange(tensor.numpy())
    result = buffers[0].copy()
    for value in buffers[1:]:
        if op == dist.ReduceOp.MIN:
            np.minimum(result, value, out=result)
        else:
            result += value
    tensor.copy_(torch.from_numpy(result))


def _group_rank(group, global_rank):
    ranks = dist.get_process_group_ranks(group)
    if global_rank not in ranks:
        raise ValueError(f"Global rank {global_rank} is not in process group {ranks}")
    return ranks.index(global_rank)


def install():
    global _installed
    if _installed:
        return
    original_new_group = dist.new_group

    @functools.wraps(original_new_group)
    def new_group(ranks=None, timeout=None, backend=None, *args, **kwargs):
        if backend == "gloo" and dist.get_world_size() > 1:
            members = range(dist.get_world_size()) if ranks is None else ranks
            from torch.distributed.distributed_c10d import _world

            group = CpuControlGroup(members, timeout)
            _world.pg_map[group] = ("gloo",)
            return group
        return original_new_group(ranks, timeout, backend, *args, **kwargs)

    dist.new_group = new_group
    _dispatch("get_backend", 0, lambda group=None: "gloo")
    _dispatch("get_process_group_ranks", 0, lambda group: list(group.members))
    _dispatch("get_rank", 0, lambda group=None: group.rank())
    _dispatch("get_world_size", 0, lambda group=None: group.size())
    _dispatch("broadcast_object_list", 2, _broadcast_object_list)
    _dispatch("all_gather_object", 2, _all_gather_object)
    _dispatch("broadcast", 2, _broadcast)
    _dispatch("all_reduce", 2, _all_reduce)
    _dispatch("barrier", 0, lambda group=None, **kwargs: group.exchange(None) and None)
    _dispatch("destroy_process_group", 0, _destroy)
    if not hasattr(dist, "get_group_rank"):
        dist.get_group_rank = _group_rank
    _installed = True
