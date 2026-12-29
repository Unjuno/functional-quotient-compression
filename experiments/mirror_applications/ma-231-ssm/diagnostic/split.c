#include <stddef.h>
void apply(float *restrict out, const float *restrict c, const float *restrict s, int n) {
    float *base=out;
    for (int role=0; role<8; ++role) {
        for (int i=0; i<n; ++i) {
            for (int j=0; j<64; ++j) {
                float x=out[2*j], y=out[2*j+1];
                out[2*j]=x*c[j]-y*s[j];
                out[2*j+1]=x*s[j]+y*c[j];
            }
            out+=128;
        }
        c+=64;
        s+=64;
    }
    for (int i=0; i<8*n*128; ++i)
        base[i]=base[i]>0?base[i]:0;
}
