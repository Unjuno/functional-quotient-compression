#include <stddef.h>
void apply(float *restrict out, const float *restrict c, const float *restrict s, int n) {
    for (int role=0; role<8; ++role) {
        for (int i=0; i<n; ++i) {
            for (int j=0; j<64; ++j) {
                float x=out[2*j], y=out[2*j+1];
                float u=x*c[j]-y*s[j], v=x*s[j]+y*c[j];
                out[2*j]=u>0?u:0;
                out[2*j+1]=v>0?v:0;
            }
            out+=128;
        }
        c+=64;
        s+=64;
    }
}
