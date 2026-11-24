"""Use CUDA's FP32 reciprocal-square-root instruction with its own backward."""

import jittor as jt
from jittor._core.dtypes import dtype_name


_RSQRT = r"""
__global__ static void inverse_root(const float* input, float* output, long long count) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) output[index] = rsqrtf(input[index]);
}
const long long count = in0->num;
inverse_root<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(in0_p, out0_p, count);
CHECK(0 == cudaGetLastError());
"""


class _InverseRoot(jt.Function):
    def execute(self, inputs):
        self.output = jt.code(inputs.shape, "float32", [inputs], cuda_src=_RSQRT)
        return self.output

    def grad(self, gradient):
        if gradient is not None:
            with jt.flag_scope(amp_reg=0):
                return (gradient * -0.5) * self.output.pow(3)
        return None


def inverse_root(inputs):
    if not inputs.is_cuda or dtype_name(inputs.dtype) != "float32" or not inputs.numel():
        raise ValueError(f"Expected a nonempty CUDA FP32 tensor, got {inputs.dtype} on {inputs.device}")
    return _InverseRoot.apply(inputs.contiguous())
