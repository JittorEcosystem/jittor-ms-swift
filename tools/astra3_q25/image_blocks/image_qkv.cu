#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
using BF=__nv_bfloat16;
constexpr int k=1280,d=3840, n=2916, total=n*d;
#define CHECK(call) do { int e=int(call); if(e){fprintf(stderr,"line %d status %d\n",__LINE__,e);return __LINE__;} }while(0)
__global__ void add_bias(BF *out,const BF *bias,const float *prod){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<total) out[i]=__float2bfloat16_rn((prod ? prod[i] : __bfloat162float(out[i]))+__bfloat162float(bias[i%d]));
}
extern "C" int project(BF *x,BF *w,BF *bias,BF *out,void *space,int mode,int choice){
    if(mode<0 || mode>2||choice<0||choice>=8) return -1;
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
    CHECK(cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,k,d,k));
    CHECK(cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,k,n,k));
    CHECK(cublasLtMatrixLayoutCreate(&C,mode==2?CUDA_R_32F:CUDA_R_16BF,d,n,d));
    CHECK(cublasLtMatmulPreferenceCreate(&pref));
    size_t bytes=1<<20;
    CHECK(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    cublasLtMatmulHeuristicResult_t choices[8]{};
    int count=0;
    CHECK(cublasLtMatmulAlgoGetHeuristic(h,desc,A,B,C,C,pref,8,choices,&count));
    if(choice>=count) {
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(A);cublasLtMatrixLayoutDestroy(B);cublasLtMatrixLayoutDestroy(C);
        cublasLtMatmulDescDestroy(desc);cublasLtDestroy(h);
        return -2;
    }
    auto algo=choices[choice];
    int id=-1;size_t written=0;
    CHECK(cublasLtMatmulAlgoConfigGetAttribute(&algo.algo,CUBLASLT_ALGO_CONFIG_ID,&id,sizeof(id),&written));
    printf("mode %d choice %d id %d workspace %zu\n",mode,choice,id,algo.workspaceSize);
    if(mode!=0 || choice!=0 || id!=30 || algo.workspaceSize!=0) return -3;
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
