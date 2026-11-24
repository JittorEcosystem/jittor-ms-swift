"""Capture a native vLLM compiler input while executing the unchanged backend."""
import argparse
import base64
import csv
from collections.abc import Mapping
from io import BytesIO
import json
import os
from pathlib import Path
import sys

import torch
from PIL import Image
from torch.fx import Node
from vllm import LLM, SamplingParams, __version__ as vllm_version
from vllm.compilation.backends import VllmBackend


def tensor_spec(value):
    if isinstance(value, torch.Tensor):
        return {
            "tensor": True,
            "dtype": str(value.dtype),
            "device": str(value.device),
            "shape": [str(dim) for dim in value.shape],
            "stride": [str(dim) for dim in value.stride()],
        }
    if isinstance(value, (torch.SymInt, torch.SymBool, torch.SymFloat)):
        return {"symbolic": str(value), "kind": type(value).__name__}
    return None


def argument(value):
    if isinstance(value, Node):
        return {"ref": value.name}
    spec = tensor_spec(value)
    if spec is not None:
        return spec
    if isinstance(value, (list, tuple)):
        kind = "tuple" if isinstance(value, tuple) else "list"
        return {"kind": kind, "items": [argument(item) for item in value]}
    if isinstance(value, Mapping):
        return {key: argument(item) for key, item in value.items()}
    if type(value) is slice:
        return {"slice": [argument(value.start), argument(value.stop), argument(value.step)]}
    if value is None or type(value) in (str, int, float, bool):
        return value
    return {"kind": type(value).__name__, "value": str(value)}


def target_name(target):
    if isinstance(target, str):
        return target
    if isinstance(target, torch._ops.OpOverload):
        return str(target)
    if callable(target) and hasattr(target, "__name__"):
        return f"{target.__module__}.{target.__name__}"
    return str(target)


def dynamic_ranges(example_inputs):
    ranges = {}
    for value in example_inputs:
        if isinstance(value, torch.Tensor):
            dimensions = value.shape
        else:
            dimensions = (value,)
        for dim in dimensions:
            if isinstance(dim, torch.SymInt):
                for name, bounds in dim.node.shape_env.var_to_range.items():
                    ranges[str(name)] = {"min": str(bounds.lower), "max": str(bounds.upper)}
    return ranges


def graph_binding(node):
    graph_arg = node.meta.get("grapharg")
    source = getattr(graph_arg, "source", None)
    if source is not None:
        return source.name()
    return None


def triton_tables(graph):
    from torch._higher_order_ops.triton_kernel_wrap import kernel_side_table

    entries = {}
    for node in graph.graph.nodes:
        if target_name(node.target) != "torch.ops.higher_order.triton_kernel_wrapper_mutation":
            continue
        index = node.kwargs["kernel_idx"]
        kernel = kernel_side_table.get_kernel(index)
        function = getattr(kernel, "fn", kernel)
        constants = kernel_side_table.get_constant_args(node.kwargs["constant_args_idx"])
        entries[node.name] = {"kernel": target_name(function), "constants": argument(constants)}
    return entries


def observe_backend(directory):
    original = VllmBackend.__call__
    sequence = 0

    def observed(self, graph, example_inputs):
        nonlocal sequence
        sequence += 1
        record = {
            "nodes": [
                {
                    "name": node.name,
                    "op": node.op,
                    "target": target_name(node.target),
                    "args": argument(node.args),
                    "kwargs": argument(node.kwargs),
                    "example": argument(node.meta.get("example_value")),
                    "binding": graph_binding(node),
                }
                for node in graph.graph.nodes
            ],
            "inputs": [argument(value) for value in example_inputs],
            "symbolic_ranges": dynamic_ranges(example_inputs),
            "triton_tables": triton_tables(graph),
            "splitting_ops": self.compilation_config.splitting_ops,
            "torch": torch.__version__,
            "vllm": vllm_version,
        }
        output = directory / f"graph-{os.getpid()}-{sequence:03d}.json"
        with output.open("x") as file:
            json.dump(record, file, indent=2)
            file.write("\n")
        return original(self, graph, example_inputs)

    VllmBackend.__call__ = observed


def realworld_request(tsv):
    csv.field_size_limit(sys.maxsize)
    with tsv.open(newline="") as file:
        row = next(csv.DictReader(file, delimiter="\t"))
    with Image.open(BytesIO(base64.b64decode(row["image"], validate=True))) as image:
        picture = image.convert("RGB")
    question = "\n".join([row["question"], *(f"{c}. {row[c]}" for c in "ABCD")])
    return [{"role": "user", "content": [
        {"type": "image_pil", "image_pil": picture},
        {"type": "text", "text": question},
    ]}]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--realworld-tsv", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    assert torch.__version__.split("+")[0] == "2.8.0"
    assert vllm_version == "0.11.0"
    assert torch.cuda.is_available() and torch.cuda.device_count() == 1

    observe_backend(args.out)
    engine = LLM(
        model=str(args.model),
        tensor_parallel_size=1,
        dtype="bfloat16",
        gpu_memory_utilization=0.9,
        max_model_len=8192,
        enforce_eager=False,
    )
    params = SamplingParams(temperature=0, max_tokens=32)
    if args.realworld_tsv:
        result = engine.chat(realworld_request(args.realworld_tsv), params, use_tqdm=False)
    else:
        result = engine.generate("Calculate the result of 15 + 27.", params, use_tqdm=False)
    generated = result[0].outputs[0]
    assert len(generated.token_ids) > 0
    graphs = sorted(args.out.glob("graph-*.json"))
    assert graphs, "No FX graph reached the real VllmBackend"
    evidence = {"graphs": [file.name for file in graphs], "token_ids": list(generated.token_ids),
                "finish_reason": generated.finish_reason, "text": generated.text}
    (args.out / "execution.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
