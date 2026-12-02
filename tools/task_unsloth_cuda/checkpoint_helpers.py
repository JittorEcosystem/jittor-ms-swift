"""Reuse the pinned checkpoint RNG/autocast helpers with Jittor tensors."""
import ast
import contextlib
import hashlib
from pathlib import Path
import os
import warnings
from typing import Any, ContextManager, Iterable, List, Optional, Tuple

from torch.utils import checkpoint, _pytree
import torch


_DEFAULT_DETERMINISM_MODE = "default"
_native_checkpoint = checkpoint.checkpoint


def noop_context_fn():
    return contextlib.nullcontext(), contextlib.nullcontext()


def _checkpoint_without_reentrant_generator(*args, **kwargs):
    raise NotImplementedError("The Torch private generator is unavailable in Jittor")


class CheckpointFunction:
    @staticmethod
    def apply(function, preserve_rng_state, *inputs):
        return _native_checkpoint(
            function, *inputs, use_reentrant=True, preserve_rng_state=preserve_rng_state,
        )


def install():
    path = Path(os.environ["UNSLOTH_PYTORCH_CHECKPOINT_SOURCE"])
    data = path.read_bytes()
    assert hashlib.sha256(data).hexdigest() == "bce92715ec3c0d3941dd74c939396686632457a2c7cf98247f3f67b351e97309"
    names = {
        "check_backward_validity", "_infer_device_type", "_get_autocast_kwargs",
        "_get_device_module", "get_device_states", "detach_variable", "DefaultDeviceType",
    }
    global tree_map
    tree_map = _pytree.tree_map
    syntax = ast.parse(data, filename=str(path))
    syntax.body = [
        node for node in syntax.body if getattr(node, "name", None) in names
    ]
    assert {node.name for node in syntax.body} == names
    exec(compile(syntax, str(path), "exec"), globals())
    globals()["DefaultDeviceType"].set_device_type("cuda")
    exports = {
        "contextlib", "ContextManager", "_DEFAULT_DETERMINISM_MODE",
        "_checkpoint_without_reentrant_generator", "noop_context_fn", "CheckpointFunction",
    }
    for name in names | exports:
        if not hasattr(checkpoint, name):
            setattr(checkpoint, name, globals()[name])
