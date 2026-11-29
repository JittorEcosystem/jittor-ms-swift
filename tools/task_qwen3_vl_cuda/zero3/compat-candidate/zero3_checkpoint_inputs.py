"""Avoid materializing checkpoint values on ZeRO-3 ranks that only need keys."""
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from pathlib import Path


@dataclass(frozen=True)
class CheckpointShape:
    shape: tuple[int, ...]


def install(model_root):
    import torch
    from safetensors import safe_open
    from transformers import core_model_loading, modeling_utils
    from transformers.integrations import deepspeed

    expected = (
        (core_model_loading, "034f860989056b7c84ee6b6fbec197ac753d16bec120a588eef053d2d674182c"),
        (modeling_utils, "2f45c2139ce633e6e3eae9290675dd5815643b37c27f2cc4dd83586fb648f7bb"),
        (deepspeed, "3fd08a9af2d9bea61953d61aac8963fd78646485575276709643212562cdd80e"),
    )
    for module, digest in expected:
        if sha256(Path(module.__file__).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Unexpected Transformers source for ZeRO-3 checkpoint loading: {module.__file__}")

    original = modeling_utils.load_state_dict
    original_transpose = core_model_loading.Transpose.convert

    @wraps(original_transpose)
    def transpose(converter, input_dict, source_patterns, target_patterns, **kwargs):
        item = next(iter(input_dict.values()), None)
        item = item[0] if isinstance(item, list) and item else item
        if not isinstance(item, CheckpointShape):
            return original_transpose(converter, input_dict, source_patterns, target_patterns, **kwargs)
        if len(input_dict) != 1:
            raise RuntimeError("Unsupported metadata-only ZeRO-3 checkpoint conversion")
        shape = list(item.shape)
        expected_shape = (tuple(kwargs["model"].get_parameter(kwargs["full_layer_name"]).shape)
                          if converter.check_dims else None)
        if tuple(shape) != expected_shape:
            first, second = converter.dim0, converter.dim1
            shape[first], shape[second] = shape[second], shape[first]
        key = converter.get_target_pattern(input_dict, source_patterns, target_patterns)
        return {key: CheckpointShape(tuple(shape))}

    core_model_loading.Transpose.convert = transpose

    original_alignment = core_model_loading.Force16BytesAlignment.convert

    @wraps(original_alignment)
    def align(converter, input_dict, source_patterns, target_patterns, **kwargs):
        item = next(iter(input_dict.values()), None)
        item = item[0] if isinstance(item, list) and item else item
        if not isinstance(item, CheckpointShape):
            return original_alignment(converter, input_dict, source_patterns, target_patterns, **kwargs)
        key = converter.get_target_pattern(input_dict, source_patterns, target_patterns)
        return {key: item}

    core_model_loading.Force16BytesAlignment.convert = align
    model_root = Path(model_root).resolve()

    @wraps(original)
    def load_state_dict(checkpoint_file, map_location="cpu", weights_only=True):
        path = Path(checkpoint_file).resolve()
        if (path.parent == model_root and path.suffix == ".safetensors"
                and map_location == "cpu" and deepspeed.is_deepspeed_zero3_enabled()
                and torch.distributed.is_initialized() and torch.distributed.get_rank() != 0):
            # Nonzero ranks match keys and validate conversion shapes.
            # Actual checkpoint values are consumed only by rank zero.
            with safe_open(str(path), framework="pt") as checkpoint:
                keys = {key: CheckpointShape(tuple(checkpoint.get_slice(key).get_shape()))
                        for key in checkpoint.keys()}
            print(f"ZERO3_CHECKPOINT_KEYS_ONLY rank={torch.distributed.get_rank()} shard={path.name}", flush=True)
            return keys
        return original(checkpoint_file, map_location=map_location, weights_only=weights_only)

    modeling_utils.load_state_dict = load_state_dict
