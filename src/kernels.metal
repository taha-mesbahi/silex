#include <metal_stdlib>
using namespace metal;
// The Rust specializer inserts H, D, QH, KH, L, EPS and THETA before this file.
// Metal weights contain contiguous packed codes followed by half2 scale/offset pairs.
// A group covers 64 values. The first value occupies the least significant bits.
template<uint B>
inline float2 unpack2(device const uint *w, uint g, uint groups, uint lane) {
    float2 affine = float2(as_type<half2>(w[groups*(2*B)+g]));
    uint z = w[g*(2*B) + lane / (16 / B)] >> ((lane * (2 * B)) & 31);
    return fma(float2(z & ((1u<<B)-1), (z>>B) & ((1u<<B)-1)), affine.x, affine.y);
}
inline void read_embedding(device const uint *w, device float2 *x, uint id, uint bits, uint2 tid) {
    if(tid.x >= H/2) return;
    uint g=id*(H/64)+tid.x/32;
    x[tid.y*(H/2)+tid.x]=bits==4 ? unpack2<4>(w,g,VOCAB*(H/64),tid.x&31) : unpack2<8>(w,g,VOCAB*(H/64),tid.x&31);
}
kernel void embed(device const uint *w [[buffer(0)]],device float2 *x [[buffer(1)]],
                  constant uint *ids [[buffer(2)]],constant uint &bits [[buffer(3)]],
                  uint2 tid [[thread_position_in_grid]]) {
    read_embedding(w,x,ids[tid.y],bits,tid);
}

// Each SIMD group resolves the previous step's 128 shards before fetching its
// portion of the winning embedding. Equal scores always select the lower ID.
kernel void embed_winner(device const uint *w [[buffer(0)]],device float2 *x [[buffer(1)]],
                         device const uint2 *pairs [[buffer(2)]],constant uint &bits [[buffer(3)]],
                         uint2 tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float best=-INFINITY;
    uint id=0xffffffff;
    for(uint i=lane;i<128;i+=32) {
        uint2 pair=pairs[i];
        float score=as_type<float>(pair.x);
        if(score>best || (score==best && pair.y<id)) { best=score; id=pair.y; }
    }
    float top=simd_max(best);
    uint winner=simd_min(best==top ? id : 0xffffffff);
    // The host rejects non-finite logits. Never index outside the embedding
    // table if an earlier pass fails while this command is already queued.
    read_embedding(w,x,winner<VOCAB && isfinite(top) ? winner : 0,bits,tid);
}

// Cooperative reads and writes, with the original 32 lane FP32 reduction.
// Avoid a threadgroup allocation proportional to H on very wide models.
kernel void rms(device const float4 *x [[buffer(0)]],device const float4 *w [[buffer(1)]],
                device float4 *y [[buffer(2)]],uint t [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_simdgroup]], uint tx [[thread_index_in_threadgroup]],
                uint threads [[threads_per_threadgroup]]) {
    x+=t*(H/4); y+=t*(H/4);
    threadgroup float scale;
#if H <= 4096
    threadgroup float4 tmp[H/4];
    for(uint i=tx;i<H/4;i+=threads) tmp[i]=x[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float *values=reinterpret_cast<threadgroup const float*>(tmp);
#else
    device const float *values=reinterpret_cast<device const float*>(x);
#endif
    if(tx<32) {
        float sum=0;
#if H <= 4096
        #pragma unroll
#endif
        for(uint i=lane;i<H;i+=32) sum+=values[i]*values[i];
        float inv=rsqrt(simd_sum(sum)/H+EPS);
        if(!lane) scale=inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tx;i<H/4;i+=threads) y[i]=x[i]*scale*w[i];
}

inline void unpack4(uint z,float2 ab,thread float4 &lo,thread float4 &hi) {
    // Keep each nibble in place and compensate with a power of two.
    // Every masked integer is exactly representable in half (at most
    // four significant bits, maximum 61440). All affine math is FP32.
    float4 xlo=float4(half4(ushort4(z)&ushort4(15,240,3840,61440)));
    float4 xhi=float4(half4(ushort4(z>>16)&ushort4(15,240,3840,61440)));
    float4 scales=ab.x*float4(1,1.0f/16,1.0f/256,1.0f/4096);
    lo=fma(xlo,scales,ab.y);
    hi=fma(xhi,scales,ab.y);
}

inline void store_projection(device float *y,device const float *aux,uint4 args,
                             uint token,uint row,float val) {
    uint idx=token*args.x+row;
    if(args.y==1) val+=y[idx];
    if(args.y==2) val+=aux[row];
    if(args.y==3) {float gate=aux[idx];val*=gate/(1.0f+exp(-gate));}
    y[idx]=val;
}

// Each lane decodes a word once for four positions. Two output rows share
// each activation load. The reduction order matches single-token decoding.
template<uint N>
inline void project_tile(device const uint *w, device const float4 *x,device float *y,
                         device const float *aux, uint4 args,uint2 group,uint lane,uint simd) {
    uint row=group.x*8+simd*2;
    uint begin=group.y*4;
    x+=args.z*(N/4);
    float acc[2][4]={};
    #pragma clang loop unroll(disable)
    for(uint word=lane;word<N/8;word+=32) {
        float4 lo[2],hi[2];
        for(uint i=0;i<2;i++) {
            uint z=w[(row+i)*(N/8)+word];
            float2 ab=float2(as_type<half2>(w[args.x*(N/8)+(row+i)*(N/64)+word/8]));
            unpack4(z,ab,lo[i],hi[i]);
        }
        for(uint t=0;t<4;t++) {
            uint token=min(begin+t,args.w-1);
            device const float4 *v=x+token*(N/4)+word*2;
            for(uint i=0;i<2;i++) {
                acc[i][t]+=dot(lo[i],v[0]);
                acc[i][t]+=dot(hi[i],v[1]);
            }
        }
    }
    for(uint t=0;t<4;t++)for(uint i=0;i<2;i++) {
        float val=simd_sum(acc[i][t]);
        if(!lane && begin+t<args.w)
            store_projection(y,aux,args,begin+t,row+i,val);
    }
}

// Two packed words always belong to the same group of 64. Use
// sum(x * (s*q+b)) = s*sum(x*q) + b*sum(x) on 16 elements in FP32.
// Each nibble stays in place. Apply the exact inverse shifts to the input
// once for every row, including both branches in the fused SwiGLU projection.
template<uint N, uint R, bool Pair, uint T>
inline void affine_dot(device const uint *w, device const uint *second,
                       device const float4 *x, uint rows, uint row, uint lane,
                       thread float (&acc)[T][R]) {
    constexpr uint stride=N/8;
    constexpr float4 lower=float4(1,1.0f/16,1.0f/256,1.0f/4096);
    for(uint word=lane*2;word<stride;word+=64) {
        float4 a[T][4];
        float sums[T]={};
        #pragma unroll
        for(uint t=0;t<T;t++) {
            for(uint k=0;k<4;k++) {
                float4 v=x[t*(N/4)+word*2+k];
                a[t][k]=v*lower;
                sums[t]+=dot(v,float4(1));
            }
        }
        #pragma unroll
        for(uint i=0;i<R;i++) {
            device const uint *base = Pair && i%2 ? second : w;
            uint r=row+(Pair ? i/2 : i);
            float2 ab=float2(as_type<half2>(base[rows*stride+r*(N/64)+word/8]));
            uint2 packed=*reinterpret_cast<device const uint2*>(base+r*stride+word);
            float dp[T]={};
            #pragma unroll
            for(uint k=0;k<2;k++) {
                uint z=packed[k];
                float4 lo=float4(half4(ushort4(z)&ushort4(15,240,3840,61440)));
                float4 hi=float4(half4(ushort4(z>>16)&ushort4(15,240,3840,61440)));
                for(uint t=0;t<T;t++) {
                    for(uint l=0;l<4;l++) {
                        dp[t]=fma(lo[l],a[t][k*2][l],dp[t]);
                        dp[t]=fma(hi[l],a[t][k*2+1][l],dp[t]);
                    }
                }
            }
            for(uint t=0;t<T;t++) acc[t][i]+=fma(dp[t],ab.x,sums[t]*ab.y);
        }
    }
    for(uint t=0;t<T;t++)for(uint i=0;i<R;i++) acc[t][i]=simd_sum(acc[t][i]);
}

// Verification uses the same dot product as single-token decoding.
// The activation buffers have 32 physical slots. Ignore the final padding lane.
template<uint N>
inline void verify2(device const uint *w, device const float4 *x,device float *y,
                    device const float *aux, uint4 args,uint2 group,uint lane,uint simd) {
    uint row=group.x*8+simd*2;
    if(row>=args.x) return;
    uint begin=group.y*2;
    float acc[2][2]={};
    affine_dot<N,2,false,2>(w,w,x+begin*(N/4),args.x,row,lane,acc);
    if(!lane)for(uint t=0;t<2 && begin+t<args.w;t++)for(uint i=0;i<2;i++)
        store_projection(y,aux,args,begin+t,row+i,acc[t][i]);
}

// One SIMD group handles 32 positions by eight Q4 output rows. Let Metal
// tell us which two elements belong to each lane instead of assuming a
// device-specific matrix layout. Each group owns a private 64-float scratchpad.
template<uint N>
inline void prefill4(device const uint *w,device const float *x,device float *y,
                     device const float *aux,uint4 args,uint group,uint lane,uint simd,
                     threadgroup float *scratch) {
    uint row=group*32+simd*8;
    scratch+=simd*64;
    scratch[lane]=float(lane);
    scratch[lane+32]=float(lane+32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 indices;
    simdgroup_load(indices,scratch,8);
    uint r[2],c[2];
    for(uint j=0;j<2;j++) {
        uint index=uint(indices.thread_elements()[j]);
        r[j]=index/8;
        c[j]=row+index%8;
    }
    simdgroup_float8x8 acc[4];
    for(uint t=0;t<4;t++) acc[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for(uint off=0;off<N;off+=64) {
        float2 par[2];
        for(uint j=0;j<2;j++)
            par[j]=float2(as_type<half2>(w[args.x*(N/8)+c[j]*(N/64)+off/64]));
        #pragma unroll 4
        for(uint k=0;k<64;k+=8) {
            simdgroup_float8x8 weights;
            for(uint j=0;j<2;j++) {
                uint z=w[c[j]*(N/8)+(off+k)/8]>>(4*r[j]);
                weights.thread_elements()[j]=fma(float(z&15),par[j].x,par[j].y);
            }
            for(uint t=0;t<4;t++) {
                simdgroup_float8x8 activations;
                simdgroup_load(activations,x+t*8*N+off+k,N);
                simdgroup_multiply_accumulate(acc[t],activations,weights,acc[t]);
            }
        }
    }
    for(uint t=0;t<4;t++)for(uint j=0;j<2;j++)
        store_projection(y,aux,args,t*8+r[j],c[j],acc[t].thread_elements()[j]);
}

// Four rows per workgroup. The prefill variant shares decoded weights across tokens.
template<uint B,uint N,uint T>
inline void project(device const uint *w, device const float4 *x,device float *y,
                    device const float *aux, uint4 args,uint2 group,uint lane,uint simd) {
    uint row=group.x*4+simd;
    if(row>=args.x) return;
    uint begin=group.y*T;
    device const uint *abuf=w+args.x*(N/64)*(2*B)+row*(N/64);
    w+=row*(N/64)*(2*B);
    x+=(args.z+begin)*(N/4);
    float acc[T]={};
    // Each lane reads one distinct word. For Q4, four complete groups
    // are consumed per SIMD iteration, including the affine parameters.
    constexpr uint words=B*2;
    constexpr uint per=32/B;
    for(uint word=lane;word<N/per;word+=32){
        uint g=word/words;
        float2 ab=float2(as_type<half2>(abuf[g]));
        uint z=w[word];
        uint4 shift=uint4(0,B,B*2,B*3);
        float4 lo=fma(float4((uint4(z)>>shift)&((1u<<B)-1)),ab.x,ab.y);
        float4 hi;
        if(B==4)hi=fma(float4((uint4(z)>>uint4(16,20,24,28))&15u),ab.x,ab.y);
        for(uint j=0;j<T;j++){
            if(T==1 || begin+j<args.w){
                device const float4 *v=x+j*(N/4)+word*(per/4);
                acc[j]+=dot(lo,v[0]);
                if(B==4)acc[j]+=dot(hi,v[1]);
            }
        }
    }
    for(uint j=0;j<T;j++){
        float val=simd_sum(acc[j]);
        if(lane==0 && (T==1 || begin+j<args.w)){
            store_projection(y,aux,args,begin+j,row,val);
        }
    }
}

// The strict and unaligned paths keep the original per-word reduction.
template<uint N, uint R, bool Pair>
inline void dot4_rows(device const uint *w, device const uint *second,
                      device const float4 *x, uint rows, uint row, uint lane,
                      thread float (&acc)[R]) {
    if(AFFINE && N%512==0) {
        float tile[1][R]={};
        affine_dot<N,R,Pair,1>(w,second,x,rows,row,lane,tile);
        for(uint i=0;i<R;i++) acc[i]=tile[0][i];
        return;
    }
    constexpr uint stride = N/8;
    #pragma unroll 2
    for(uint word=lane; word<stride; word+=32) {
        float4 a=x[2*word], b=x[2*word+1];
        #pragma unroll
        for(uint i=0;i<R;i++) {
            device const uint *base = Pair && i%2 ? second : w;
            uint r=Pair ? i/2 : i;
            uint z=base[(row+r)*stride+word];
            float2 ab=float2(as_type<half2>(base[rows*stride+(row+r)*(N/64)+word/8]));
            float4 lo,hi;
            unpack4(z,ab,lo,hi);
            acc[i]+=dot(lo,a);
            acc[i]+=dot(hi,b);
        }
    }
    #pragma unroll
    for(uint i=0;i<R;i++) acc[i]=simd_sum(acc[i]);
}

template<uint N>
inline void decode(device const uint *w, device const float4 *x, device float *y,
                   device const float *aux, uint4 args, uint group, uint lane, uint simd) {
    constexpr uint R=DECODE_ROWS;
    uint row=(group*DECODE_GROUPS+simd)*R;
    if(row>=args.x) return;
    float acc[R]={};
    dot4_rows<N,R,false>(w,w,x+args.z*(N/4),args.x,row,lane,acc);
    if(!lane) {
        for(uint i=0;i<R;i++) {
            store_projection(y,aux,args,0,row+i,acc[i]);
        }
    }
}

kernel void qkv4(device const uint *wq [[buffer(0)]],device const uint *wk [[buffer(1)]],
                 device const uint *wv [[buffer(2)]],device const float4 *x [[buffer(3)]],
                 device float *q [[buffer(4)]],device float *k [[buffer(5)]],device float *v [[buffer(6)]],
                 device const float *bq [[buffer(7)]], device const float *bk [[buffer(8)]],
                 device const float *bv [[buffer(9)]], constant uint &bias [[buffer(10)]],
                 uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                 uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R=DECODE_ROWS;
    uint id=(group*DECODE_GROUPS+simd)*R;
    bool query=id<QH*D, key=id<(QH+KH)*D;
    uint row=query?id:(key?id-QH*D:id-(QH+KH)*D);
    device const uint *w=query?wq:(key?wk:wv);
    device float *out=query?q:(key?k:v);
    device const float *b=query?bq:(key?bk:bv);
    float acc[R]={};
    dot4_rows<H,R,false>(w,w,x,query?QH*D:KH*D,row,lane,acc);
    if(!lane) for(uint i=0;i<R;i++) out[row+i]=bias ? acc[i]+b[row+i] : acc[i];
}

// Compute both FFN branches together, keeping the gate in registers.
kernel void swiglu4(device const uint *gate [[buffer(0)]],device const uint *up [[buffer(1)]],
                    device const float4 *x [[buffer(2)]],device float *u [[buffer(3)]],
                    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                    uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R=DECODE_ROWS/2;
    uint row=(group*DECODE_GROUPS+simd)*R;
    float acc[2*R]={};
    dot4_rows<H,2*R,true>(gate,up,x,FF,row,lane,acc);
    if(!lane) for(uint i=0;i<R;i++){
        float g=acc[i*2];
        u[row+i]=acc[i*2+1]*(g/(1.0f+exp(-g)));
    }
}

constant uint STRIDE = 2*KH*(D+4)*L;
inline device char *kv_address(device char *kv,uint t,uint layer,uint head) {
    return kv+t*STRIDE+(2*KH*layer+head)*(D+4);
}

kernel void rotate_store(device float *q [[buffer(0)]],device float *k [[buffer(1)]],
                         device float *v [[buffer(2)]],device char *kv [[buffer(3)]],
                         constant uint4 &args [[buffer(4)]],
                         device const float *qw [[buffer(5)]],device const float *kw [[buffer(6)]],
                         uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint t=group.y, pos=args.x+t, head=group.x;
    bool query=head<QH;
    bool value=head>=QH+KH;
    device float *x=query ? q+(t*QH+head)*D :
        (value ? v+(t*KH+head-QH-KH)*D : k+(t*KH+head-QH)*D);
    if(!value) {
        float norm=1;
        if(args.z){
            float ss=0;
            for(uint j=lane;j<D;j+=32) ss+=x[j]*x[j];
            norm=rsqrt(simd_sum(ss)/D+EPS);
        }
        device const float *w=query ? qw : kw;
        for(uint i=lane;i<D/2;i+=32){
            float angle=float(pos)*pow(THETA,-float(i)/(D/2));
            float a=x[i], b=x[i+D/2];
            if(args.z){a*=norm*w[i]; b*=norm*w[i+D/2];}
            x[i]=a*cos(angle)-b*sin(angle);
            x[i+D/2]=a*sin(angle)+b*cos(angle);
        }
        if(query)return;
        simdgroup_barrier(mem_flags::mem_device);
    }
    float peak=1e-12f;
    for(uint i=lane;i<D;i+=32) peak=max(peak,abs(x[i]));
    float scale=simd_max(peak)/127.0f;
    device char *dst=kv_address(kv,pos,args.y,head-QH);
    if(!lane) *reinterpret_cast<device float*>(dst)=scale;
    for(uint i=lane;i<D;i+=32) dst[i+4]=char(clamp(round(x[i]/scale),-127.0f,127.0f));
}

// Partition the sequence across eight SIMD groups per query head.
// Merge the eight local softmaxes using their maxima and partition sums.
kernel void attend(device const float *q [[buffer(0)]],device char *kv [[buffer(1)]],
                   device float *out [[buffer(2)]],constant uint4 &args [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                   uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[8][D], peaks[8], sums[8];
    uint h=group.x, index=(group.y*QH+h)*D+lane;
    float query[D/32],acc[D/32]={};
    for(uint j=0;j<D/32;j++)query[j]=q[index+j*32];
    float m=-INFINITY,total=0;
    for(uint t=part;t<=args.x+group.y;t+=8){
        device char *k=kv_address(kv,t,args.y,h/(QH/KH));
        device char *v=k+KH*(D+4);
        float dotp=0;
        for(uint j=0;j<D/32;j++)dotp+=query[j]*float(k[4+lane+j*32]);
        float score=simd_sum(dotp)*(*reinterpret_cast<device float*>(k))*rsqrt(float(D));
        float peak=max(score,m),old=exp(m-peak),weight=exp(score-peak);
        total=total*old+weight;
        m=peak;
        float vs=weight*(*reinterpret_cast<device float*>(v));
        for(uint j=0;j<D/32;j++)acc[j]=acc[j]*old+float(v[4+lane+j*32])*vs;
    }
    if(!lane){peaks[part]=m;sums[part]=total;}
    for(uint j=0;j<D/32;j++)partial[part][lane+32*j]=acc[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(part!=0)return;
    float peak=peaks[0];
    for(uint t=1;t<8;t++)peak=max(peak,peaks[t]);
    total=0;
    for(uint j=0;j<D/32;j++)acc[j]=0;
    for(uint t=0;t<8;t++){
        float factor=exp(peaks[t]-peak);
        total+=sums[t]*factor;
        for(uint j=0;j<D/32;j++)acc[j]+=partial[t][lane+32*j]*factor;
    }
    for(uint j=0;j<D/32;j++)out[index+j*32]=acc[j]/total;
}

// Return only one winning ID per shard. Preserve first-index tie breaking.
kernel void shortlist(device const float *logits [[buffer(0)]],device uint2 *pairs [[buffer(1)]],
                      constant uint &vocab [[buffer(2)]],uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]){
    float best=-INFINITY;
    uint id=0xffffffff;
    for(uint i=group.x*32+lane;i<vocab;i+=128*32){
        float v=logits[group.y*vocab+i];
        if(!isfinite(v))v=INFINITY;
        if(v>best){best=v;id=i;}
    }
    float top=simd_max(best);
    uint winner=simd_min(top==best?id:0xffffffff);
    if(!lane)pairs[group.y*128+group.x]=uint2(as_type<uint>(top),winner);
}

// Prefill only. One threadgroup reuses a 32 by 64 decoded tile across 32
// positions. All input buffers have 32 physical rows, including a partial batch.
// Rows beyond the logical batch are independent and are never written back.
template<uint B,uint N>
inline void prefill(device const uint *w, device const float *x,device float *y,
                    device const float *aux, uint4 args,uint group,uint lane,uint simd,
                    threadgroup float *tile, threadgroup float *result) {
    uint row=group*32;
    uint tx=simd*32+lane;
    uint r=(simd/2)*16,c=(simd%2)*16;
    simdgroup_float8x8 acc[4];
    for(uint i=0;i<4;i++)acc[i]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
    for(uint off=0;off<N;off+=64){
        for(uint i=simd;i<32;i+=4){
            float2 v=unpack2<B>(w,(row+i)*(N/64)+off/64,args.x*(N/64),lane);
            tile[i*64+2*lane]=v.x;
            tile[i*64+2*lane+1]=v.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<64;k+=8){
            simdgroup_float8x8 a,b,u,v;
            simdgroup_load(a,x+r*N+off+k,N);
            simdgroup_load(b,x+(r+8)*N+off+k,N);
            simdgroup_load(u,tile+c*64+k,64,ulong2(0),true);
            simdgroup_load(v,tile+(c+8)*64+k,64,ulong2(0),true);
            simdgroup_multiply_accumulate(acc[0],a,u,acc[0]);
            simdgroup_multiply_accumulate(acc[1],a,v,acc[1]);
            simdgroup_multiply_accumulate(acc[2],b,u,acc[2]);
            simdgroup_multiply_accumulate(acc[3],b,v,acc[3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(uint i=0;i<4;i++)simdgroup_store(acc[i],result+(r+(i/2)*8)*32+c+(i%2)*8,32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint i=tx;i<args.w*32;i+=128){
        uint idx=(i/32)*args.x+row+i%32;
        float val=result[i];
        if(args.y==1) val+=y[idx];
        if(args.y==2) val+=aux[row+i%32];
        if(args.y==3){float gate=aux[idx];val*=gate/(1.0f+exp(-gate));}
        y[idx]=val;
    }
}
