// Qwen3 MoE. One SIMD group per router row. Rank ties go to the lower ID.
kernel void route_logits(device const float *router [[buffer(0)]],device const float *n [[buffer(1)]],
    device float *scores [[buffer(2)]],uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    float dp=0;
    for(uint i=lane;i<H;i+=32) dp+=router[group.x*H+i]*n[group.y*H+i];
    float sum=simd_sum(dp);
    if(!lane) scores[group.y*EXPERTS+group.x]=sum;
}
kernel void route_select(device float *scores [[buffer(0)]],device uint2 *choices [[buffer(1)]],
    uint t [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    scores+=t*EXPERTS;
    choices+=t*TOPK;
    float values[(EXPERTS+31)/32];
    for(uint i=0;i<(EXPERTS+31)/32;i++)
        values[i]=lane+i*32<EXPERTS?scores[lane+i*32]:-INFINITY;
    float peak=0,sum=0,factors[TOPK];
    uint chosen[TOPK];
    for(uint r=0;r<TOPK;r++){
        float local=-INFINITY;
        uint index=0xffffffff;
        for(uint i=0;i<(EXPERTS+31)/32;i++)if(values[i]>local){
            local=values[i];index=lane+i*32;
        }
        float top=simd_max(local);
        uint id=simd_min(local==top?index:0xffffffffu);
        if(!r){
            peak=top;
            if(!RENORM){
                for(uint i=0;i<(EXPERTS+31)/32;i++) sum+=exp(values[i]-peak);
                sum=simd_sum(sum);
            }
        }
        chosen[r]=id<EXPERTS?id:0;
        factors[r]=exp(top-peak);
        if(RENORM)sum+=factors[r];
        if(id<EXPERTS && index==id)values[id/32]=-INFINITY;
    }
    if(!lane)for(uint r=0;r<TOPK;r++)
        choices[r]=uint2(chosen[r],as_type<uint>(factors[r]/sum));
}

// Each slot is [gate, up, down], each matrix [codes, affine parameters].
constant uint PROJ_WORDS=(H/64)*EXPERT_FF*9;
kernel void expert_up(device const uint *w [[buffer(0)]], device const float4 *n [[buffer(1)]],
    device const uint2 *choices [[buffer(2)]],device float *tmp [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R=DECODE_ROWS/2;
    uint row=(group.x*DECODE_GROUPS+simd)*R;
    w+=choices[group.y].x*(3*PROJ_WORDS);
    float acc[2*R]={};
    dot4_rows<H,2*R,true>(w,w+PROJ_WORDS,n+(group.y/TOPK)*(H/4),EXPERT_FF,row,lane,acc);
    if(!lane)for(uint i=0;i<R;i++){
        float gate=acc[2*i];
        tmp[group.y*EXPERT_FF+row+i]=acc[2*i+1]*(gate/(1.0f+exp(-gate)));
    }
}
kernel void expert_down(device const uint *w [[buffer(0)]], device const float4 *tmp [[buffer(1)]],
    device const uint2 *choices [[buffer(2)]],device float *parts [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row=(group.x*DECODE_GROUPS+simd)*DECODE_ROWS;
    w+=(choices[group.y].x*3+2)*PROJ_WORDS;
    float acc[DECODE_ROWS]={};
    dot4_rows<EXPERT_FF,DECODE_ROWS,false>(w,w,tmp+group.y*(EXPERT_FF/4),H,row,lane,acc);
    if(!lane)for(uint i=0;i<DECODE_ROWS;i++)parts[group.y*H+row+i]=acc[i];
}
kernel void expert_reduce(device float *x [[buffer(0)]],device const float *parts [[buffer(1)]],
    device const uint2 *choices [[buffer(2)]], uint2 id [[thread_position_in_grid]]) {
    if(id.x>=H) return;
    float sum=0;
    for(uint j=0;j<TOPK;j++){
        uint i=id.y*TOPK+j;
        sum+=parts[i*H+id.x]*as_type<float>(choices[i].y);
    }
    x[id.y*H+id.x]+=sum;
}
