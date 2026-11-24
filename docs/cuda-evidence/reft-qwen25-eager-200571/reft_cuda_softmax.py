"""Use fixed FP32 warp reductions for Qwen eager BF16 attention softmax."""

import jittor as jt
import torch
from torch.nn import functional as F
from functools import lru_cache


_original = F.softmax


@lru_cache(maxsize=128)
def _softmax_kernels(length):
    padded = 1 << (length - 1).bit_length()
    lanes = min(padded, 32)
    items = padded // lanes
    common = f"""
constexpr int columns = {length};
constexpr int lanes = {lanes};
constexpr int items = {items};
constexpr int threads = 128;

__device__ __forceinline__ float sum_lanes(float val, unsigned mask) {{
    #pragma unroll
    for (int offset = lanes / 2; offset; offset /= 2)
        val = __fadd_rn(val, __shfl_xor_sync(mask, val, offset, lanes));
    return val;
}}
"""
    launch = """
    const long long rows = in0->num / columns;
    const long long groups = threads / lanes;
    eager_softmax<<<(rows + groups - 1) / groups, threads, 0, cudaStreamPerThread>>>(
        in0_p, EXTRAS out0_p, rows);
    CHECK(0 == cudaGetLastError());
"""
    forward = """
__global__ static void eager_softmax(const float* input, float* output, long long rows) {
    const long long row = ((long long) blockIdx.x * threads + threadIdx.x) / lanes;
    const int lane = threadIdx.x % lanes;
    if (row >= rows) return;
    const unsigned mask = __activemask();
    input += row * columns;
    output += row * columns;
    float values[items];
    float maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = lane + i * lanes;
        values[i] = col < columns ? input[col] : -INFINITY;
        maximum = maximum > values[i] ? maximum : values[i];
    }
    #pragma unroll
    for (int offset = lanes / 2; offset; offset /= 2) {
        const float peer = __shfl_xor_sync(mask, maximum, offset, lanes);
        maximum = maximum < peer ? peer : maximum;
    }
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        values[i] = expf(__fsub_rn(values[i], maximum));
        total = __fadd_rn(total, values[i]);
    }
    total = sum_lanes(total, mask);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = lane + i * lanes;
        if (col < columns)
            output[col] = __fdiv_rn(values[i], total);
    }
}
""" + launch.replace("EXTRAS ", "")
    backward = """
__global__ static void eager_softmax(const float* output, const float* upstream,
                                    float* dx, long long rows) {
    const long long row = ((long long)blockIdx.x * threads + threadIdx.x) / lanes;
    const int lane = threadIdx.x % lanes;
    if (row >= rows) return;
    const unsigned mask = __activemask();
    output += row * columns;
    upstream += row * columns;
    dx += row * columns;
    float prob[items], product[items];
    float total = 0.f;
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = lane + i * lanes;
        prob[i] = col < columns ? output[col] : 0.f;
        product[i] = col < columns ? __fmul_rn(prob[i], upstream[col]) : 0.f;
        total = __fadd_rn(total, product[i]);
    }
    total = sum_lanes(total, mask);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = lane + i * lanes;
        if (col < columns)
            dx[col] = fmaf(-prob[i], total, product[i]);
    }
}
""" + launch.replace("EXTRAS", "in1_p,")
    return common, forward, backward


class _AttentionSoftmax(jt.Function):
    def execute(self, scores):
        self.header, forward, self.backward_source = _softmax_kernels(scores.shape[-1])
        self.output = jt.code(scores.shape, "float32", [scores],
                              cuda_header=self.header, cuda_src=forward)
        return self.output

    def grad(self, gradient):
        if gradient is None:
            return None
        return jt.code(self.output.shape, "float32", [self.output, gradient.contiguous()],
                       cuda_header=self.header, cuda_src=self.backward_source)


def _softmax(input, dim=None, _stacklevel=3, dtype=None):
    if (
        dtype == torch.float32
        and input.dtype == torch.bfloat16
        and input.is_cuda
        and input.ndim == 4
        and dim in (-1, input.ndim - 1)
        and 0 < input.shape[-1] <= 2048
        and input.numel()
    ):
        with jt.flag_scope(amp_reg=0):
            return _AttentionSoftmax.apply(input.float().contiguous())
    return _original(input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)


F.softmax = _softmax
