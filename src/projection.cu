// NVRTC specializes BITS and COLS. Each warp performs one packed dot product.
extern "C" __global__ void matvec(const unsigned *w, const float *x, float *out, unsigned rows){
    const unsigned row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=rows) return;
    float sum=0;
    for(unsigned g=0;g<COLS/64;g++){
        const unsigned at=(row*(COLS/64)+g)*(BITS*2+1);
        const unsigned a=w[at];
        const unsigned short lo=a,hi=a>>16;
        float scale,bias;
        asm("cvt.f32.f16 %0, %1;" : "=f"(scale) : "h"(lo));
        asm("cvt.f32.f16 %0, %1;" : "=f"(bias) : "h"(hi));
        unsigned pair=w[at+1+lane/(16/BITS)]>>((lane*BITS*2)%32);
        unsigned mask=(1u<<BITS)-1, col=g*64+lane*2;
        sum+=(scale*(pair&mask)+bias)*x[col];
        sum+=(scale*((pair>>BITS)&mask)+bias)*x[col+1];
    }
    for(unsigned i=16;i;i/=2)sum+=__shfl_down_sync(0xffffffff,sum,i);
    if(!lane)out[row]=sum;
}
