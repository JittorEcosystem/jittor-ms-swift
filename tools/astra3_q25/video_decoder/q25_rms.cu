// Restricted inference path for Qwen2.5-VL-3B's 2048-wide language RMSNorm.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>

namespace {
using BF = __nv_bfloat16;
constexpr int kWidth = 2048;
constexpr int kThreads = 1024;
using SumBlock = cub::BlockReduce<float, kThreads>;

__global__ void language_rms(const BF* input, const BF* gain, BF* output) {
    __shared__ SumBlock::TempStorage scratch;
    __shared__ float inv;
    int lane = threadIdx.x;
    int base = blockIdx.x * kWidth;
    float first = __bfloat162float(input[base + lane]);
    float total = first * first;
    int tail = lane + kThreads;
    if (tail < kWidth) {
        float second = __bfloat162float(input[base + tail]);
        total = fmaf(second, second, total);
    }
    float sum = SumBlock(scratch).Reduce(total, cub::Sum{}, kThreads);
    if (lane == 0) inv = rsqrtf(sum / float(kWidth) + 1.e-6f);
    __syncthreads();
    for (int i = lane; i < kWidth; i += kThreads) {
        BF unscaled = __float2bfloat16_rn(__bfloat162float(input[base+i]) * inv);
        output[base+i] = __hmul(unscaled, gain[i]);
    }
}
}

extern "C" int q25_rms(const void* input, const void* gain, void* output,
                      int rows, cudaStream_t stream) {
    if (rows <= 0 || !input || !gain || !output) return cudaErrorInvalidValue;
    language_rms<<<rows,kThreads,0,stream>>>(
        static_cast<const BF*>(input), static_cast<const BF*>(gain),
        static_cast<BF*>(output));
    return cudaGetLastError();
}
