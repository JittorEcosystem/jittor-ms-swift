#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include "flash.h"
#include "flash_fwd_kernel.h"
using T=Flash_fwd_kernel_traits<128,64,128,4,false,false,cutlass::bfloat16_t>;
using P=flash::Flash_fwd_params;
using BF=__nv_bfloat16;
template<bool split> __global__ void decode_step(P p) {
    flash::compute_attn_splitkv<T,false,false,false,false,true,false,split,false>(p);
}
template<int L> __global__ void combine(P p){
    flash::combine_attn_seqk_parallel<T,4,L,true>(p);
}
extern "C" int decode(BF *q,BF *k,BF *v,BF *out,float *temp,int n,int splits) {
    if(n<2717 || n>2779 || splits<1 || splits>32)return -1;
    P p{};
    p.q_ptr=q;p.k_ptr=k;p.v_ptr=v;p.o_ptr=out;
    p.q_row_stride=p.o_row_stride=2048;
    p.k_row_stride=p.v_row_stride=256;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=128;
    p.softmax_lse_ptr=temp;
    p.softmax_lseaccum_ptr=temp+256;
    p.oaccum_ptr=temp+1024;
    p.is_bf16=true;p.total_q=1;p.b=1;
    p.h=16;p.h_k=2;p.h_h_k_ratio=8;
    p.seqlen_q=1;p.seqlen_k=n;
    p.seqlen_q_rounded=128;p.seqlen_k_rounded=(n+127)/128*128;
    p.d=p.d_rounded=128;
    p.scale_softmax=static_cast<float>(1.0/sqrt(128.0));
    p.scale_softmax_log2=p.scale_softmax*M_LOG2E;
    p.scale_softmax_rp_dropout=p.scale_softmax;
    p.rp_dropout=p.p_dropout=1.f;p.p_dropout_in_uint8_t=255;
    p.window_size_left=p.window_size_right=-1;
    p.num_splits=splits;
    auto f=splits>1?decode_step<true>:decode_step<false>;
    auto rc=cudaFuncSetAttribute(f,cudaFuncAttributeMaxDynamicSharedMemorySize,T::kSmemSize);
    if(rc!=cudaSuccess)return int(rc);
    f<<<dim3(1,splits,16),T::kNThreads,T::kSmemSize>>>(p);
    if(splits>1){
        if(splits<=2)combine<1><<<4,128>>>(p);
        else if(splits<=4)combine<2><<<4,128>>>(p);
        else if(splits<=8)combine<3><<<4,128>>>(p);
        else if(splits<=16)combine<4><<<4,128>>>(p);
        else combine<5><<<4,128>>>(p);
    }
    return int(cudaDeviceSynchronize());
}
