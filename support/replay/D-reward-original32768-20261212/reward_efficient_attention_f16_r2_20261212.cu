// D-private standalone adapter over the pinned official ATen CUDA kernel.
#include <cuda_runtime.h>
#include <cstdint>
#include <tuple>
#include <ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h>
using DKernel=PyTorchMemEffAttention::AttentionKernel<cutlass::half_t,
    cutlass::arch::Sm80,true,64,128,128,true,true>;
extern "C" int d_reward_efficient_shared_bytes() {
    return static_cast<int>(sizeof(DKernel::SharedStorage));
}
extern "C" int d_reward_efficient_f16(
    const void* q,const void* k,const void* v,const void* bias,void* out,
    int batches,int heads,int queries,int keys,
    int64_t bias_stride_b,int64_t bias_stride_h,int bias_stride_m,
    float scale,int causal) {
    if (batches<=0 || heads<=0 || queries<=0 || keys<=0 ||
        queries>INT32_MAX/128 || keys>INT32_MAX/128 ||
        heads>INT32_MAX/128 || causal<0 || causal>1) return -1;
    const void* pointers[]={q,k,v,out};
    for (const void* p:pointers)
        if (!p || reinterpret_cast<uintptr_t>(p)%16) return -2;
    if (bias && reinterpret_cast<uintptr_t>(bias)%16) return -3;
    DKernel::Params p;
    p.query_ptr=static_cast<const cutlass::half_t*>(q);
    p.key_ptr=static_cast<const cutlass::half_t*>(k);
    p.value_ptr=static_cast<const cutlass::half_t*>(v);
    p.attn_bias_ptr=static_cast<const cutlass::half_t*>(bias);
    p.output_ptr=static_cast<cutlass::half_t*>(out);
    p.output_accum_ptr=nullptr; p.logsumexp_ptr=nullptr;
    p.scale=scale; p.head_dim=128; p.head_dim_value=128;
    p.num_queries=queries; p.num_keys=keys; p.num_keys_absolute=keys;
    p.num_batches=batches; p.num_heads=heads;
    p.q_strideM=128; p.k_strideM=128; p.v_strideM=128;
    p.q_strideH=queries*128; p.k_strideH=keys*128; p.v_strideH=keys*128;
    p.q_strideB=int64_t(heads)*queries*128;
    p.k_strideB=int64_t(heads)*keys*128; p.v_strideB=p.k_strideB;
    p.o_strideM=heads*128;
    p.bias_strideB=bias_stride_b; p.bias_strideH=bias_stride_h;
    p.bias_strideM=bias_stride_m;
    p.custom_mask_type=causal?DKernel::CausalFromTopLeft:DKernel::NoCustomMask;
    p.use_dropout=false; p.dropout_prob=0.0f;
    auto err=cudaFuncSetAttribute(
        PyTorchMemEffAttention::attention_kernel_batched_impl<DKernel>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(DKernel::SharedStorage));
    if (err!=cudaSuccess) return static_cast<int>(err);
    PyTorchMemEffAttention::attention_kernel_batched_impl<DKernel>
        <<<p.getBlocksGrid(),p.getThreadsGrid(),sizeof(DKernel::SharedStorage),0>>>(p);
    err=cudaGetLastError();
    if (err!=cudaSuccess) return static_cast<int>(err);
    return static_cast<int>(cudaDeviceSynchronize());
}
