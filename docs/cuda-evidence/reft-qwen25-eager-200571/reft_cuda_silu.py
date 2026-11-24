"""Evaluate CUDA BF16 SiLU with a single rounding in value and gradient."""
from functools import wraps

import jittor as jt
import torch
from torch.nn import functional as F


_original = F.silu

_header = r"""
__global__ static void silu_forward(long long size, const float* x, float* y) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i < size) y[i] = __fdiv_rn(x[i], __fadd_rn(1.f, expf(-x[i])));
}

__global__ static void silu_backward(long long size, const float* x,
                                     const float* dy, float* dx) {
    const long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (i >= size) return;
    float s = __fdiv_rn(1.f, __fadd_rn(1.f, expf(-x[i])));
    dx[i] = __fmul_rn(__fmul_rn(dy[i], s), fmaf(x[i], __fsub_rn(1.f, s), 1.f));
}
"""


class _Silu(jt.Function):
    def execute(self, x):
        self.x = x.contiguous()
        return jt.code(x.shape, "float32", [self.x], cuda_header=_header, cuda_src=r"""
            long long size = in0->num;
            silu_forward<<<(size + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                size, in0_p, out0_p);
            CHECK(0 == cudaGetLastError());
        """)

    def grad(self, dy):
        if dy is None:
            return None
        with jt.flag_scope(amp_reg=0):
            return jt.code(self.x.shape, "float32", [self.x, dy.contiguous()],
                           cuda_header=_header, cuda_src=r"""
                long long size = in0->num;
                silu_backward<<<(size + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    size, in0_p, in1_p, out0_p);
                CHECK(0 == cudaGetLastError());
            """)


@wraps(_original)
def silu(input, inplace=False):
    if inplace or not input.is_cuda or input.dtype != torch.bfloat16 or not input.numel():
        return _original(input, inplace=inplace)
    with torch.autocast(device_type="cuda", enabled=False), jt.flag_scope(amp_reg=0):
        return _Silu.apply(input.float()).to(input.dtype)


F.silu = silu
jt.nn.silu = silu
jt.nn.functional.silu = silu
