# Explicit CPU AWQ integration entry

A private acceptance process first enables the installed Jittor independent torch
namespace, then explicitly calls
jittor_ms_swift.awq_jittor_cpu.install_awq_jittor_cpu(). Only the genuine published
TorchNamespace and CPU route can enable this backend. Ordinary package imports
do not load tensor libraries; a Native PyTorch call does not import Jittor.
The frozen Swift source remains unchanged.

The backend retains the original AutoAWQ GEMM int4, group-128 packed layout,
reuses AutoAWQ unpacking, and uses Jittor matmul and autograd on CPU. Scales and
optional bias first use the BF16 buffer conversion observed in Native IPEX;
packed integers retain their values. Training-first and fresh inference-first
bias lifecycles remain explicit. This route does not provide or claim IPEX math.

Real AutoAWQ, Transformers and PEFT dependencies and provenance must be normally
installed and verified. The current acceptance preparation uses a private
AutoAWQ GELUTanh compatibility commit retaining all original Requires-Dist.
This source commit has no new finite, whole-model or paired acceptance result
and adds no passes.

## Lifetime

Opt in from a dedicated CPU candidate process. Repeated installation checks the runtime and both bindings. Once all users have finished, call `uninstall_awq_jittor_cpu()`. This restores the bindings still owned by this installation and reports external replacements without overwriting them. A failed GEMM validation restores the previous version and propagates the original error.
