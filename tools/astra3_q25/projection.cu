#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
using BF=__nv_bfloat16;
constexpr int d=1280, n=2916, total=n*d;
#define CHECK(call) do { int e=int(call); if(e){fprintf(stderr,"line %d status %d\n",__LINE__,e);return __LINE__;} }while(0)
__global__ void add_bias(BF *out,const BF *bias,const float *prod){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<total) out[i]=__float2bfloat16_rn((prod ? prod[i] : __bfloat162float(out[i]))+__bfloat162float(bias[i%d]));
}
extern "C" int project(BF *x,BF *w,BF *bias,BF *out,void *space,int mode){
    if(mode<0 || mode>2) return -1;
    cublasLtHandle_t h;
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t A,B,C;
    cublasLtMatmulPreference_t pref;
    CHECK(cublasLtCreate(&h));
    CHECK(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    CHECK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    if(mode==0){
        cublasLtEpilogue_t epi=CUBLASLT_EPILOGUE_BIAS;
        CHECK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&epi,sizeof(epi)));
        CHECK(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_BIAS_POINTER,&bias,sizeof(bias)));
    }
    CHECK(cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,d,d,d));
    CHECK(cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,d,n,d));
    CHECK(cublasLtMatrixLayoutCreate(&C,mode==2?CUDA_R_32F:CUDA_R_16BF,d,n,d));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t bytes=1<<20;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    cublasLtMatmulHeuristicResult_t algo{};
    int count=0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(h,desc,A,B,C,C,pref,1,&algo,&count));
    if(!count) return -2;
    float alpha=1.f,beta=0.f;
    float *prod=mode==2 ? reinterpret_cast<float*>(static_cast<char*>(space)+bytes) : nullptr;
    void *dst=mode==2 ? static_cast<void*>(prod) : static_cast<void*>(out);
    CHECK(cublasLtMatmul(h,desc,&alpha,w,A,x,B,&beta,dst,C,dst,C,&algo.algo,space,bytes,nullptr));
    if(mode) add_bias<<<(total+255)/256,256>>>(out,bias,prod);
    CHECK(cudaDeviceSynchronize());
    CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CHECK(cublasLtMatrixLayoutDestroy(A));CHECK(cublasLtMatrixLayoutDestroy(B));CHECK(cublasLtMatrixLayoutDestroy(C));
    CHECK(cublasLtMatmulDescDestroy(desc));CHECK(cublasLtDestroy(h));
    return 0;
}
