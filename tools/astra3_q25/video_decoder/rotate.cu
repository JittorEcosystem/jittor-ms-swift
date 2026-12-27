#include <cuda_bf16.h>
#include <cuda_runtime.h>
using BF = __nv_bfloat16;
__global__ void mrope(const BF *x,const int *pos,BF *out,int rows,int width,int mode){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=rows*width/2) return;
    int j=i%64, a=i/64*128+j, b=a+64;
    int axis=j<16?0:(j<40?1:2);
    float angle=pos[axis*rows+a/width]*(1.f/powf(1000000.f,j/64.f));
    BF c=__float2bfloat16_rn(cosf(angle)),s=__float2bfloat16_rn(sinf(angle));
    BF u=x[a],v=x[b];
    if(!mode){
        out[a]=__hsub_rn(__hmul_rn(u,c),__hmul_rn(v,s));
        out[b]=__hadd_rn(__hmul_rn(v,c),__hmul_rn(u,s));
    }else{
        out[a]=__float2bfloat16_rn(float(u)*float(c)-float(v)*float(s));
        out[b]=__float2bfloat16_rn(float(v)*float(c)+float(u)*float(s));
    }
}
extern "C" int rotate(const BF *x,const int *pos,BF *out,int rows,int width,int mode){
    if(rows<=0 || (width!=2048 && width!=256)) return -1;
    mrope<<<(rows*width/2+255)/256,256>>>(x,pos,out,rows,width,mode);
    return cudaGetLastError();
}
