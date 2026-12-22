# MiniCPM-V 4.6 single-image numerical replay

[中文](README.md) · [Configured L2 evidence](../../evidence/f-astra2-minicpmv46-l2-20261223.en.md)

This directory preserves 11 numerical functions from Step 291034.0. Each function was checked against the original script by comparing its syntax tree. Additional import guards require Transformers 5.7.0, the Jittor Torch shim and one visible CUDA device. The extracted module was checked statically. The CUDA evidence comes from the full script before extraction.

In the configured isolated inference process, add this directory to the module search path. Call the following once after constructing the official engine and before inference.

```python
from reduction_replay import configure

configure(engine.model)
```

Use only with the recorded BF16 configuration, 231 input positions and single-token decoding. The function replaces selected forward methods on the current model instance for the life of the process. Keep the assertions enabled to check chunk size, tensor shapes and gradient state.

The module covers language model reductions and recurrence. Supply the weights, image, vision preprocessing bridge, compiled extensions and runtime separately. It leaves the installed Transformers files and default Jittor behavior unchanged.
