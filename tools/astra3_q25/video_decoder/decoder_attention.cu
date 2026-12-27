#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include "flash.h"
#include "flash_fwd_kernel.h"
template<class T>
__global__ void forward_tile(flash::Flash_fwd_params p){
    flash::compute_attn<T,false,true,false,false,false,true,false,false>(p);
}
template<int M, int N>
int dispatch(flash::Flash_fwd_params& p) {
    using T=Flash_fwd_kernel_traits<128,M,N,4,false,false,cutlass::bfloat16_t>;
    auto f=forward_tile<T>;
    auto rc=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,T::kSmemSize);
    if(rc!=cudaSuccess) return int(rc);
    f<<<dim3((p.seqlen_q+M-1)/M,1,p.h),T::kNThreads,T::kSmemSize>>>(p);
    return int(cudaDeviceSynchronize());
}
using BF = __nv_bfloat16;
extern "C" int causal(BF *q, BF *k, BF *v, int *cu, BF *out, float *lse, int n, int tile) {
    if (n != 2716) return -1;
    flash::Flash_fwd_params p{};
    p.q_ptr=q; p.k_ptr=k; p.v_ptr=v; p.o_ptr=out;
    p.q_row_stride=p.o_row_stride=2048;
    p.k_row_stride=p.v_row_stride=256;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=128;
    p.cu_seqlens_q=p.cu_seqlens_k=cu;
    p.softmax_lse_ptr=lse; p.is_bf16=true; p.total_q=n; p.b=1;
    p.h=16; p.h_k=2; p.h_h_k_ratio=8;
    p.seqlen_q=p.seqlen_k=n; p.seqlen_q_rounded=p.seqlen_k_rounded=(n+127)/128*128;
    p.d=p.d_rounded=128;
    p.scale_softmax=static_cast<float>(1.0/sqrt(128.0));
    p.scale_softmax_log2=p.scale_softmax*M_LOG2E;
    p.scale_softmax_rp_dropout=p.scale_softmax;
    p.rp_dropout=p.p_dropout=1.f; p.p_dropout_in_uint8_t=255;
    p.window_size_left=-1; p.window_size_right=0; p.is_causal=true;
    p.is_seqlens_k_cumulative=true; p.unpadded_lse=true;
    if(tile==32) return dispatch<128,32>(p);
    if(tile==64) return dispatch<64,64>(p);
    if(tile==128) return dispatch<64,128>(p);
    return -2;
}
