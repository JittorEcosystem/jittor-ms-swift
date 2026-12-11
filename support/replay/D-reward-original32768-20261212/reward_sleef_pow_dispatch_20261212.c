/* D-private independent SLEEF 3.8 adapter with real CPU ISA dispatch. */
#include <immintrin.h>
#include <stdint.h>
#include <math.h>
extern __m512 Sleef_powf16_u10avx512f(__m512,__m512);
extern __m256 Sleef_powf8_u10avx2(__m256,__m256);
int d_sleef_avx512_available(void) {
    __builtin_cpu_init();return __builtin_cpu_supports("avx512f")!=0;
}
int d_sleef_avx2_available(void) {
    __builtin_cpu_init();return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
int d_sleef_cpu_available(void) {
    return d_sleef_avx512_available() || d_sleef_avx2_available();
}
int d_sleef_vector_width(void) {
    return d_sleef_avx512_available()?16:(d_sleef_avx2_available()?8:0);
}
__attribute__((target("avx512f")))
int d_sleef_pow_f32_avx512(int64_t n,const float*x,const float*y,float*out) {
    if(n<0)return -2;
    int64_t i=0;
    for(;i+32<=n;i+=32) {
        _mm512_storeu_ps(out+i,Sleef_powf16_u10avx512f(_mm512_loadu_ps(x+i),_mm512_loadu_ps(y+i)));
        _mm512_storeu_ps(out+i+16,Sleef_powf16_u10avx512f(_mm512_loadu_ps(x+i+16),_mm512_loadu_ps(y+i+16)));
    }
    for(;i<n;i++)out[i]=powf(x[i],y[i]);
    return 0;
}
__attribute__((target("avx2,fma")))
int d_sleef_pow_f32_avx2(int64_t n,const float*x,const float*y,float*out) {
    if(n<0)return -2;
    int64_t i=0;
    /* Preserve the frozen ATen 32-element grouping; each result is lane-local. */
    for(;i+32<=n;i+=32) {
        for(int j=0;j<32;j+=8)
            _mm256_storeu_ps(out+i+j,Sleef_powf8_u10avx2(_mm256_loadu_ps(x+i+j),_mm256_loadu_ps(y+i+j)));
    }
    for(;i<n;i++)out[i]=powf(x[i],y[i]);
    return 0;
}
int d_sleef_pow_f32(int64_t n,const float*x,const float*y,float*out) {
    if(d_sleef_avx512_available())return d_sleef_pow_f32_avx512(n,x,y,out);
    if(d_sleef_avx2_available())return d_sleef_pow_f32_avx2(n,x,y,out);
    return -1;
}
