"""FP32 last-dimension mean with the CUDA vectorized warp reduction order."""

import jittor as jt


_ROW_MEAN = r"""
__global__ static void row_mean(const float* input, float* output,
                                int columns, long long rows) {
    const int lane = threadIdx.x % 32;
    const long long row = ((long long)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const float* values = input + row * columns;
    float column_sum[4] = {};
    for (int col = 4 * lane; col < columns; col += 128) {
        const float4 group = reinterpret_cast<const float4*>(values + col)[0];
        column_sum[0] = __fadd_rn(column_sum[0], group.x);
        column_sum[1] = __fadd_rn(column_sum[1], group.y);
        column_sum[2] = __fadd_rn(column_sum[2], group.z);
        column_sum[3] = __fadd_rn(column_sum[3], group.w);
    }
    float reduced = column_sum[0];
    #pragma unroll
    for (int i = 1; i < 4; ++i)
        reduced = __fadd_rn(reduced, column_sum[i]);
    for (int delta = 16; delta; delta /= 2)
        reduced = __fadd_rn(reduced, __shfl_down_sync(0xffffffff, reduced, delta));
    if (lane == 0)
        output[row] = __fmul_rn(reduced, __fdiv_rn(1.0f, (float)columns));
}

const int columns = in0->shape[in0->shape.size() - 1];
const long long rows = in0->num / columns;
row_mean<<<(rows + 15) / 16, 512, 0, cudaStreamPerThread>>>(
    in0_p, out0_p, columns, rows);
CHECK(0 == cudaGetLastError());
"""


class _RowMean(jt.Function):
    def execute(self, inputs):
        self.shape = tuple(inputs.shape)
        return jt.code(self.shape[:-1] + (1,), "float32", [inputs], cuda_src=_ROW_MEAN)

    def grad(self, gradient):
        if gradient is None:
            return None
        with jt.flag_scope(amp_reg=0):
            return gradient.broadcast(self.shape) * (1.0 / self.shape[-1])


def mean_last_dim(inputs):
    """Use the warp-per-row schedule selected by CUDA for dense FP32 inputs."""
    columns = inputs.shape[-1]
    rows = inputs.numel() // columns if columns else 0
    if not inputs.is_cuda or columns % 4 or not 128 <= columns <= 8160 or rows < 16:
        return inputs.mean(-1, keepdim=True)
    # CUDA float4 loads require the materialized input base to be aligned.
    return _RowMean.apply(inputs.contiguous())
