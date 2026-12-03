# Custom Nemotron model CPU verification

The pinned Swift `ff5128777dd3dc5538f1a95fbcc29442c327d7d2` entrypoints `examples/custom/model.py` and `examples/custom/model_hf.py` passed on login node `cscg-qh00` with zero GPUs. The runs used official Nemotron-Mini-4B-Instruct weights, the original prompt, `temperature=0`, `max_tokens=512`, and the original Swift/Jinja output equality assertion.

Both entrypoints passed their Swift/Jinja equality assertion independently on native PyTorch CPU and Jittor 2.0.2 CPU. Jittor compatibility diagnostics were empty. Complete generated texts differed across runtimes.

The first Jittor load failed at `torch.load(map_location='meta')). A safetensors file was staged after verifying the names, shapes, dtypes, and values of all 324 converted tensors. Both official Python files ran unchanged. The `model.py` Python process emitted its pass marker before the outer shell reported a syntax error from a concurrent edit to its launcher. The `model_hf.py` run used the corrected launcher.

[Machine-readable receipt](custom-nemotron-cpu.json)
