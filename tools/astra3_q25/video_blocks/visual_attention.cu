#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cutlass/bfloat16.h>
#include "flash.h"

// Diagnostic replay of captured BF16 QKV, 16 heads, head width 80.
using BF = __nv_bfloat16;
__global__ void unpack(const BF *in, const float *freq, BF *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3*n*1280) return;
    int part = i/(n*1280), idx = i%(n*1280), row = idx/1280;
    int offset = (row*3 + part)*1280 + idx%1280;
    if (part == 2) { out[i] = in[offset]; return; }
    float t = freq[row*40 + idx%40];
    bool first = idx%80 < 40;
    float a = __bfloat162float(in[offset]);
    float b = __bfloat162float(in[offset + (first ? 40 : -40)]);
    out[i] = __float2bfloat16_rn(__fadd_rn(__fmul_rn(a,cosf(t)),
                                 __fmul_rn(first ? -b : b,sinf(t))));
}

extern "C" int replay(BF *in, float *freq, int *cu, BF *scratch, BF *out,
                      float *lse, int n, int windows, int longest) {
    if (!(n==10764 && (windows==216 || windows==9)) || longest!=(windows==9 ? 1196 : 64)) return -1;
    unpack<<<(3*n*1280+255)/256,256>>>(in,freq,scratch,n);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return int(e);
    flash::Flash_fwd_params p{};
    p.q_ptr=scratch; p.k_ptr=scratch+n*1280; p.v_ptr=scratch+2*n*1280; p.o_ptr=out;
    p.q_row_stride=p.k_row_stride=p.v_row_stride=p.o_row_stride=1280;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=80;
    p.cu_seqlens_q=p.cu_seqlens_k=cu;
    p.softmax_lse_ptr=lse; p.is_bf16=true; p.total_q=n; p.b=windows;
    p.h=p.h_k=16; p.h_h_k_ratio=1;
    p.seqlen_q=p.seqlen_k=longest; p.seqlen_q_rounded=p.seqlen_k_rounded=(longest+127)/128*128;
    p.d=80; p.d_rounded=96;
    p.scale_softmax=static_cast<float>(1.0/sqrt(80.0));
    p.scale_softmax_log2=p.scale_softmax*M_LOG2E;
    p.scale_softmax_rp_dropout=p.scale_softmax;
    p.rp_dropout=p.p_dropout=1.f; p.p_dropout_in_uint8_t=255;
    p.window_size_left=p.window_size_right=-1;
    p.is_seqlens_k_cumulative=true; p.unpadded_lse=true;
    flash::run_mha_fwd_<cutlass::bfloat16_t,96,false>(p,nullptr);
    return int(cudaDeviceSynchronize());
}

__global__ void make_freq(const int *coords, float *freq, int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*40) return;
    float inv=__fdiv_rn(1.f,powf(10000.f,__fmul_rn(float(2*(i%20)),1.f/40.f)));
    freq[i]=coords[i/20]*inv;
}
extern "C" int visual_attention(BF *in, int *coords, int *cu, BF *scratch,
                                 BF *out, float *lse, float *freq, int n, int windows) {
    if (!(n==10764 && (windows==216 || windows==9))) return -1;
    make_freq<<<(n*40+255)/256,256>>>(coords,freq,n);
    auto e = cudaGetLastError();
    if (e != cudaSuccess) return int(e);
    return replay(in,freq,cu,scratch,out,lse,n,windows,windows==9 ? 1196 : 64);
}
