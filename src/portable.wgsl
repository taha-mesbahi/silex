// The runtime prepends BITS and COLS for a particular packed matrix shape.
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
var<workgroup> scratch: array<f32,256>;

@compute @workgroup_size(32,8)
fn matvec(@builtin(local_invocation_id) tid: vec3<u32>,
          @builtin(workgroup_id) gid: vec3<u32>) {
    let row=gid.x*8u+tid.y;
    let lane=tid.x;
    let slot=tid.y*32u+lane;
    var acc=0.0;
    if row < arrayLength(&out) {
        for(var g=0u;g<COLS/64u;g++) {
            let at=(row*(COLS/64u)+g)*(BITS*2u+1u);
            let affine=unpack2x16float(weights[at]);
            let word=weights[at+1u+lane/(16u/BITS)]>>((lane*BITS*2u)%32u);
            let mask=(1u<<BITS)-1u;
            let col=g*64u+lane*2u;
            acc+=(f32(word&mask)*affine.x+affine.y)*x[col];
            acc+=(f32((word>>BITS)&mask)*affine.x+affine.y)*x[col+1u];
        }
    }
    scratch[slot]=acc;
    for(var step=16u;step>0u;step/=2u) {
        workgroupBarrier();
        if lane<step {scratch[slot]+=scratch[slot+step];}
    }
    if lane==0u && row<arrayLength(&out) {out[row]=scratch[slot];}
}
