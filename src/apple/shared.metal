// Shared by every projection. args = (rows, mode, first position, positions).
inline void store_projection(device float *y,device const float *aux,uint4 args,
                             uint token,uint row,float val) {
    uint idx=token*args.x+row;
    if(args.y==1) val+=y[idx];
    if(args.y==2) val+=aux[row];
    if(args.y==3) {float gate=aux[idx];val*=gate/(1.0f+exp(-gate));}
    y[idx]=val;
}

// One KV slot per position. Each head stores an FP32 scale and D INT8 values,
// all key heads of a layer first and then its value heads.
constant uint STRIDE=2*KH*(D+4)*L;
inline device char *kv_address(device char *kv,uint t,uint layer,uint head) {
    return kv+t*STRIDE+(2*KH*layer+head)*(D+4);
}
