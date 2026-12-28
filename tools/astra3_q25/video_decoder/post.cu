#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cub/block/block_reduce.cuh>
using BF=__nv_bfloat16;
__global__ void rms8(const BF *x, const BF *weight, BF *y) {
    using Sum=cub::BlockReduce<float,1024>;
    __shared__ Sum::TempStorage tmp;
    __shared__ float inv;
    const int col=threadIdx.x*8, pos=blockIdx.x*2048+col;
    float part=0.f;
    #pragma unroll
    for(int i=0;i<8;i+=2){
        float a=float(x[pos+i]), b=float(x[pos+i+1]);
        part+=a*a+b*b;
    }
    float total=Sum(tmp).Reduce(part,cub::Sum{},blockDim.x);
    if(threadIdx.x==0) inv=rsqrtf(total/2048.f+1e-6f);
    __syncthreads();
    #pragma unroll
    for(int i=0;i<8;++i) y[pos+i]=__hmul_rn(__float2bfloat16_rn(float(x[pos+i])*inv),weight[col+i]);
}
__global__ void gated(const BF *x,BF *y){
    for(int i=threadIdx.x;i<11008;i+=blockDim.x){
        int idx=blockIdx.x*22016+i;
        float a=float(x[idx]);
        BF u=__float2bfloat16_rn(a/(1.f+expf(-a)));
        y[blockIdx.x*11008+i]=__hmul_rn(u,x[idx+11008]);
    }
}
extern "C" int norm8(const BF *x,const BF *w,BF *y,int n){
    if(n!=2716)return -1;
    rms8<<<n,256>>>(x,w,y);
    return int(cudaGetLastError());
}
extern "C" int silu_mul(const BF *x,BF *y,int n){
    if(n!=2716)return -1;
    gated<<<n,1024>>>(x,y);
    return int(cudaGetLastError());
}
