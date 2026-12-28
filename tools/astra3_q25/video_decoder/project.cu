#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
using BF=__nv_bfloat16;
__global__ void add(BF *y,const BF *b,const float *fp) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    y[i]=__float2bfloat16_rn((fp?fp[i]:float(y[i]))+float(b[i]));
}
extern "C" int gemv(const BF *x,const BF *w,const BF *bias,BF *y,float *tmp,int mode){
    if(mode<0 || mode>2)return -1;
    cublasHandle_t h;
    if(cublasCreate(&h))return -2;
    if(cudaMemcpy(y,bias,2560*sizeof(BF),cudaMemcpyDeviceToDevice))return -3;
    float alpha=1.f,beta=(mode==0?1.f:0.f);
    void *dst=mode==2?(void*)tmp:(void*)y;
    auto rc=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,2560,1,2048,&alpha,w,CUDA_R_16BF,2048,x,CUDA_R_16BF,2048,&beta,dst,mode==2?CUDA_R_32F:CUDA_R_16BF,2560,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    if(!rc && mode)add<<<10,256>>>(y,bias,mode==2?tmp:nullptr);
    cublasDestroy(h);
    return rc?int(rc):int(cudaDeviceSynchronize());
}
