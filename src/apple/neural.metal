// Prompt projections on the matrix units of Apple10 GPUs (M5 and later).
//
// These units take 16-bit activations. Rounding FP32 activations to FP16 would
// cost about three decimal digits, so each value is split into two FP16 parts
// that together keep 22 bits. The packed 4-bit codes are read in place and are
// exact integers. Scales, offsets and all sums stay in FP32.
//
// For one group of 64 inputs:  s*sum(x*q) + b*sum(x),  x = 2^e*(hi + lo/2048)
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
constant float LOW=2048.0f;
// SHARED

// Layout for an input of width N: hi half[BATCH][N], lo half[BATCH][N], then
// float2(sum, 2^e)[BATCH][N/G]. Each group of G values shares an exponent,
// which prevents FP16 overflow and keeps both parts away from subnormals.
template<uint N,uint G>
inline void split(device const float *x,device half *p,uint2 group,uint lane) {
    uint at=group.y*N+group.x*G+lane;
    float v[G/32],peak=0,sum=0;
    for(uint i=0;i<G/32;i++){v[i]=x[at+32*i];peak=max(peak,abs(v[i]));sum+=v[i];}
    int e;
    frexp(simd_max(peak),e);
    for(uint i=0;i<G/32;i++) {
        float u=v[i]*ldexp(1.0f,-e);
        half hi=half(u);
        p[at+32*i]=hi;
        p[BATCH*N+at+32*i]=half((u-float(hi))*LOW);
    }
    sum=simd_sum(sum);
    if(!lane) reinterpret_cast<device float2*>(p+2*BATCH*N)[group.y*(N/G)+group.x]=
        float2(sum,ldexp(1.0f,e));
}

// One SIMD group computes P positions by 16 rows.
template<uint N,uint P>
inline void multiply_tile(device uint *w,device half *p,device float *y,device const float *aux,
                   uint4 args,uint2 group,uint simd) {
    constexpr uint R=16;
    constexpr auto shape=matmul2d_descriptor(P,R,64,false,true,false,matmul2d_descriptor::mode::multiply);
    matmul2d<shape,execution_simdgroup> op;
    using Input=tensor<device half,extents<int,64,P>,tensor_inline>;
    using Codes=tensor<device uint4b_format,extents<int,64,R>,tensor_inline>;
    array<int,2> stride={1,int(N)};
    uint row=(group.x*4+simd)*R,pos=args.z+group.y*P;
    device float2 *meta=reinterpret_cast<device float2*>(p+2*BATCH*N);
    device uchar *codes=reinterpret_cast<device uchar*>(w)+row*(N/2);
    auto hi=op.template get_destination_cooperative_tensor<Input,Codes,float>();
    auto lo=op.template get_destination_cooperative_tensor<Input,Codes,float>();
    // Ask Metal which elements belong to this lane. The host checks the
    // results on the actual device before it enables this path.
    constexpr uint COUNT=P*R/32;
    uint param[COUNT],info[COUNT];
    ushort2 index[COUNT];
    float acc[COUNT];
    #pragma clang loop unroll(full)
    for(ushort i=0;i<COUNT;i++) {
        auto c=hi.get_multidimensional_index(i);
        index[i]=ushort2(c[0],c[1]);
        param[i]=args.x*(N/8)+(row+index[i].x)*(N/64);
        info[i]=(pos+index[i].y)*(N/64);
        acc[i]=0;
    }
    for(uint g=0;g<N/64;g++) {
        Codes q(codes+g*32,extents<int,64,R>(),stride);
        Input a(p+pos*N+g*64,extents<int,64,P>(),stride);
        Input b(p+(BATCH+pos)*N+g*64,extents<int,64,P>(),stride);
        op.run(a,q,hi);
        op.run(b,q,lo);
        #pragma clang loop unroll(full)
        for(ushort i=0;i<COUNT;i++) {
            float2 affine=float2(as_type<half2>(w[param[i]+g])),m=meta[info[i]+g];
            float dot=fma(lo[i],1.0f/LOW,hi[i])*m.y;
            acc[i]+=fma(dot,affine.x,m.x*affine.y);
        }
    }
    #pragma clang loop unroll(full)
    for(ushort i=0;i<COUNT;i++)
        if(pos+index[i].y<args.w) store_projection(y,aux,args,pos+index[i].y,row+index[i].x,acc[i]);
}

// Prompt attention. One SIMD group owns a query head and 16 positions. It walks
// the INT8 cache in chunks of 64 slots, always aligned to slot 0, so a position
// gets the same bits wherever its page starts. Softmax stays in FP32.
kernel void attend(device half *p [[buffer(0)]],device char *kv [[buffer(1)]],
                   device float *out [[buffer(2)]],constant uint4 &args [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint P=QUERIES,T=CHUNK,N=QH*D;
    constexpr auto match=matmul2d_descriptor(P,T,D,false,true,false,matmul2d_descriptor::mode::multiply);
    constexpr auto blend=matmul2d_descriptor(P,D,T,false,false,false,matmul2d_descriptor::mode::multiply);
    matmul2d<match,execution_simdgroup> score;
    matmul2d<blend,execution_simdgroup> mix;
    using Query=tensor<device half,extents<int,D,P>,tensor_inline>;
    using Slots=tensor<device int8_t,extents<int,D,T>,tensor_inline>;
    using Weights=tensor<threadgroup half,extents<int,T,P>,tensor_inline>;
    threadgroup float grid[P*T];
    threadgroup half part[2*P*T];
    threadgroup float4 state[P];
    uint h=group.x,first=args.z+group.y*P,at=first*N+h*D;
    uint last=args.x+min(first+P,args.w)-1;
    array<int,2> rows={1,int(N)},slots={1,int(STRIDE)},packed={1,int(T)};
    Query hi(p+at,extents<int,D,P>(),rows),lo(p+BATCH*N+at,extents<int,D,P>(),rows);
    device float2 *meta=reinterpret_cast<device float2*>(p+2*BATCH*N);
    auto s=score.template get_destination_cooperative_tensor<Query,Slots,float>();
    auto o=mix.template get_destination_cooperative_tensor<Weights,Slots,float>();
    constexpr uint SCORES=P*T/32,VALUES=P*D/32;
    ushort2 cell[SCORES],dest[VALUES];
    float acc[VALUES];
    #pragma clang loop unroll(full)
    for(ushort i=0;i<SCORES;i++){auto c=s.get_multidimensional_index(i);cell[i]=ushort2(c[0],c[1]);}
    #pragma clang loop unroll(full)
    for(ushort i=0;i<VALUES;i++){auto c=o.get_multidimensional_index(i);dest[i]=ushort2(c[0],c[1]);acc[i]=0;}
    // state = (running peak, running sum, rescale factor, exponent of the weights)
    if(lane<P) state[lane]=float4(-INFINITY,0,0,0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint t0=0;t0<=last;t0+=T) {
        device char *k=kv_address(kv,t0,args.y,h/(QH/KH)),*v=k+KH*(D+4);
        Slots keys(reinterpret_cast<device int8_t*>(k+4),extents<int,D,T>(),slots);
        Slots values(reinterpret_cast<device int8_t*>(v+4),extents<int,D,T>(),slots);
        float high[SCORES];
        score.run(hi,keys,s);
        #pragma clang loop unroll(full)
        for(ushort i=0;i<SCORES;i++) high[i]=s[i];
        score.run(lo,keys,s);
        #pragma clang loop unroll(full)
        for(ushort i=0;i<SCORES;i++) {
            uint t=cell[i].x,pos=first+cell[i].y;
            float scale=*reinterpret_cast<device float*>(k+t*STRIDE)*meta[pos*QH+h].y;
            float z=fma(s[i],1.0f/LOW,high[i])*scale*rsqrt(float(D));
            grid[cell[i].y*T+t]=t0+t<=args.x+pos?z:-INFINITY;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint J=T/32;
        float scale[J];
        for(uint j=0;j<J;j++) scale[j]=*reinterpret_cast<device float*>(v+(lane+32*j)*STRIDE);
        for(uint i=0;i<P;i++) {
            float w[J],top=-INFINITY,sum=0,big=0;
            for(uint j=0;j<J;j++){w[j]=grid[i*T+lane+32*j];top=max(top,w[j]);}
            float2 before=state[i].xy;
            float peak=max(before.x,simd_max(top)),old=exp(before.x-peak);
            for(uint j=0;j<J;j++) {
                w[j]=exp(w[j]-peak);
                sum+=w[j];
                // Slots after this position have a zero weight. Their scale may
                // come from an earlier request, so it must not set the exponent.
                w[j]=w[j]==0?0.0f:w[j]*scale[j];
                big=max(big,abs(w[j]));
            }
            float total=before.y*old+simd_sum(sum);
            int e;
            frexp(simd_max(big),e);
            for(uint j=0;j<J;j++) {
                float u=w[j]*ldexp(1.0f,-e);
                half a=half(u);
                part[i*T+lane+32*j]=a;
                part[(P+i)*T+lane+32*j]=half((u-float(a))*LOW);
            }
            if(!lane) state[i]=float4(peak,total,old,ldexp(1.0f,e));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        Weights coarse(part,extents<int,T,P>(),packed),fine(part+P*T,extents<int,T,P>(),packed);
        mix.run(coarse,values,o);
        #pragma clang loop unroll(full)
        for(ushort i=0;i<VALUES;i++){float4 r=state[dest[i].y];acc[i]=fma(acc[i],r.z,o[i]*r.w);}
        mix.run(fine,values,o);
        #pragma clang loop unroll(full)
        for(ushort i=0;i<VALUES;i++) acc[i]=fma(o[i],state[dest[i].y].w/LOW,acc[i]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma clang loop unroll(full)
    for(ushort i=0;i<VALUES;i++) {
        uint pos=first+dest[i].y;
        if(pos<args.w) out[pos*N+h*D+dest[i].x]=acc[i]/state[dest[i].y].y;
    }
}
