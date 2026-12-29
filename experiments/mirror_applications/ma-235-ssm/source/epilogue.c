#include <immintrin.h>
#include <stdint.h>
void scalar(float *y,const float *a,const float *b,const uint8_t *ids,int n){
    for(int i=0;i<n;i++,y+=128){
        const float *c=a+64*ids[i], *s=b+64*ids[i];
        for(int j=0;j<64;j++){
            float x=y[2*j], z=y[2*j+1];
            float u=x*c[j]-z*s[j], v=x*s[j]+z*c[j];
            y[2*j]=u>0?u:0;
            y[2*j+1]=v>0?v:0;
        }
    }
}
void simd(float *y,const float *a,const float *b,const uint8_t *ids,int n){
    __m256i idx=_mm256_setr_epi32(0,0,1,1,2,2,3,3);
    for(int i=0;i<n;i++,y+=128){
        const float *c=a+64*ids[i], *s=b+64*ids[i];
        for(int j=0;j<64;j+=4){
            __m256 x=_mm256_loadu_ps(y+2*j);
            __m256 cosv=_mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(c+j)),idx);
            __m256 sinv=_mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(s+j)),idx);
            __m256 r=_mm256_addsub_ps(_mm256_mul_ps(x,cosv),_mm256_mul_ps(_mm256_permute_ps(x,0xb1),sinv));
            _mm256_storeu_ps(y+2*j,_mm256_max_ps(r,_mm256_setzero_ps()));
        }
    }
}
