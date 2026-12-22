//! A whole transformer pass is encoded into one Metal command buffer.
use crate::Output;
use crate::{
    BATCH, Backend,
    model::{Mlp, Model},
    weights::Matrix,
};
use anyhow::{Result, anyhow, ensure};
use metal::*;
use objc::rc::autoreleasepool;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap};

const STORAGE: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
type Pipeline = ComputePipelineState;
pub struct Apple {
    queue: CommandQueue,
    vectors: Vec<Buffer>,
    weights: Vec<Buffer>,
    projections: Vec<[Pipeline; 4]>,
    affine: bool,
    qkv: Pipeline,
    swiglu: Pipeline,
    shortlist: Pipeline,
    pairs: [Buffer; 2],
    embed_winner: Pipeline,
    embed: Pipeline,
    rms: Pipeline,
    rotate: Pipeline,
    attention: Pipeline,
    x: Buffer,
    n: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    a: Buffer,
    g: Buffer,
    u: Buffer,
    logits: Buffer,
    kv: Buffer,
}

// Each SIMD group consumes two projections per output in the SwiGLU kernel.
// The other kernels use the same register budget for separate output rows.
const DECODE_GROUPS: usize = 2;
fn decode_rows(width: usize) -> usize {
    if width >= 2048 { 4 } else { 2 }
}

fn source(m: &Model, affine: bool) -> String {
    let c = &m.c;
    let mut code = format!(
        "#define AFFINE {affine}\n#define FF {}u\n#define VOCAB {}u\n#define DECODE_GROUPS {DECODE_GROUPS}u\n#define DECODE_ROWS {}u\n#define H {}u\n#define D {}u\n#define QH {}u\n#define KH {}u\n#define L {}u\n#define EPS {:?}f\n#define THETA {:?}f\n{}",
        c.ff,
        c.vocab,
        decode_rows(c.width),
        c.width,
        c.dim(),
        c.heads,
        c.kv,
        c.depth,
        c.eps,
        c.rope_theta,
        include_str!("kernels.metal")
    );
    let shapes = m
        .matrices
        .iter()
        .map(|w| (w.bits, w.cols))
        .collect::<BTreeSet<_>>();
    for (bits, n) in shapes {
        let prefill = if bits == 4 {
            format!(
                "threadgroup float scratch[4*64];\n    prefill4<{n}>(w,x,y,aux,args,group,lane,simd,scratch);"
            )
        } else {
            format!(
                "threadgroup float tile[32*64], result[32*32];\n    prefill<{bits},{n}>(w,x,y,aux,args,group,lane,simd,tile,result);"
            )
        };
        code += &format!(
            r#"
kernel void pre_{bits}_{n}(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const float *aux [[buffer(3)]],constant uint4 &args [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){{
    {prefill}
}}
"#
        );
        for tile in [1, 2, 4] {
            if tile == 2 && !(affine && bits == 4 && n % 512 == 0) {
                continue;
            }
            let body = if bits == 4 && tile == 1 {
                format!("decode<{n}>(w,x,y,aux,args,group.x,lane,simd);")
            } else if tile == 2 {
                format!("verify2<{n}>(w,x,y,aux,args,group,lane,simd);")
            } else if bits == 4 {
                format!(
                    "if(args.w==1) project<4,{n},1>(w,x,y,aux,args,group,lane,simd); else if(args.x%8==0) project_tile<{n}>(w,x,y,aux,args,group,lane,simd); else project<4,{n},4>(w,x,y,aux,args,group,lane,simd);"
                )
            } else {
                format!("project<{bits},{n},{tile}>(w,x,y,aux,args,group,lane,simd);")
            };
            code += &format!(
                r#"
kernel void mv_{bits}_{n}_{tile}(device const uint *w [[buffer(0)]],device const float4 *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const float *aux [[buffer(3)]],constant uint4 &args [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){{
    {body}
}}
"#
            );
        }
    }
    code
}
fn size(x: usize, y: usize) -> MTLSize {
    MTLSize::new(x as _, y as _, 1)
}
fn bytes(e: &ComputeCommandEncoderRef, index: u64, data: &[u32]) {
    e.set_bytes(
        index,
        std::mem::size_of_val(data) as _,
        data.as_ptr().cast(),
    );
}
fn bind<const N: usize>(e: &ComputeCommandEncoderRef, p: &Pipeline, b: &[&Buffer; N]) {
    e.set_compute_pipeline_state(p);
    e.set_buffers(0, &b.map(|buf| Some(buf.as_ref())), &[0; N]);
}

// Split the packed groups directly into a single, equally sized Metal allocation.
// Adjacent lanes can now read a full cache line of codes without skipping headers.
fn upload_matrix(d: &DeviceRef, mat: &mut Matrix) -> Buffer {
    let words = std::mem::take(&mut mat.words);
    let stride = mat.bits * 2;
    let buffer = d.new_buffer(std::mem::size_of_val(&words[..]) as _, STORAGE);
    // This new shared buffer is CPU-accessible and not yet bound to any GPU work.
    // The slice covers the whole allocation and is dropped before returning it.
    let dst =
        unsafe { std::slice::from_raw_parts_mut(buffer.contents().cast::<u32>(), words.len()) };
    let (codes, affine) = dst.split_at_mut(words.len() / (stride + 1) * stride);
    affine
        .par_iter_mut()
        .zip(codes.par_chunks_exact_mut(stride))
        .zip(words.par_chunks_exact(stride + 1))
        .with_min_len(4096)
        .for_each(|((param, out), group)| {
            *param = group[0];
            out.copy_from_slice(&group[1..]);
        });
    buffer
}

enum Input<'a> {
    Ids(&'a [u32]),
    Winner(&'a Buffer),
}

// At most two commands are queued. A cancelled stream or a failed command
// must drain its successor before the session's shared buffers can be reused.
struct Flight<'a> {
    cmd: CommandBuffer,
    pairs: &'a Buffer,
    count: usize,
    vocab: usize,
}
impl Drop for Flight<'_> {
    fn drop(&mut self) {
        if !matches!(
            self.cmd.status(),
            MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error
        ) {
            self.cmd.wait_until_completed();
        }
    }
}
impl Flight<'_> {
    fn read(self) -> Result<Vec<u32>> {
        self.cmd.wait_until_completed();
        ensure!(
            self.cmd.status() == MTLCommandBufferStatus::Completed,
            "Metal execution failed"
        );
        // The command buffer is complete and the shared allocation outlives this read.
        let winners = unsafe {
            std::slice::from_raw_parts(self.pairs.contents().cast::<[u32; 2]>(), self.count * 128)
        };
        winners
            .as_chunks::<128>()
            .0
            .iter()
            .map(|shards| {
                let mut best = f32::NEG_INFINITY;
                let mut index = u32::MAX;
                for &[bits, id] in shards {
                    let value = f32::from_bits(bits);
                    if value > best || (value == best && id < index) {
                        best = value;
                        index = id;
                    }
                }
                ensure!(
                    best.is_finite() && (index as usize) < self.vocab,
                    "invalid Metal logit"
                );
                Ok(index)
            })
            .collect()
    }
}

impl Apple {
    pub fn new(m: &mut Model, len: usize, strict: bool) -> Result<Self> {
        let affine = !strict && m.c.width >= 2048 && m.c.width.is_multiple_of(512);
        autoreleasepool(|| {
            ensure!(
                m.c.num_experts == 0,
                "Metal currently supports dense FFNs only"
            );
            let d = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
            let options = CompileOptions::new();
            options.set_fast_math_enabled(false);
            let lib = d
                .new_library_with_source(&source(m, affine), &options)
                .map_err(|e| anyhow!("{e}"))?;
            let pipeline = |name: &str| -> Result<Pipeline> {
                let f = lib.get_function(name, None).map_err(|e| anyhow!("{e}"))?;
                let p = d
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| anyhow!("{e}"))?;
                ensure!(p.thread_execution_width() == 32, "expected 32 lanes");
                Ok(p)
            };
            let mut compiled = HashMap::new();
            let mut projections = vec![];
            for w in &m.matrices {
                let name = format!("mv_{}_{}", w.bits, w.cols);
                if !compiled.contains_key(&name) {
                    let tile4 = pipeline(&format!("{name}_4"))?;
                    let verify = if affine && w.bits == 4 && w.cols.is_multiple_of(512) {
                        pipeline(&format!("{name}_2"))?
                    } else {
                        tile4.clone()
                    };
                    compiled.insert(
                        name.clone(),
                        [
                            pipeline(&format!("{name}_1"))?,
                            tile4,
                            pipeline(&format!("pre_{}_{}", w.bits, w.cols))?,
                            verify,
                        ],
                    );
                }
                projections.push(compiled[&name].clone());
                ensure!(
                    w.words.len() * 4 <= d.max_buffer_length() as usize,
                    "weight exceeds device buffer limit"
                );
            }
            let c = &m.c;
            let floats = |n| d.new_buffer((BATCH * n * 4usize) as _, STORAGE);
            let upload = |words: &[u8]| {
                d.new_buffer_with_data(words.as_ptr().cast(), words.len() as _, STORAGE)
            };
            let v = m
                .vectors
                .iter()
                .map(|x| upload(bytemuck::cast_slice(x)))
                .collect();
            let embed = pipeline("embed")?;
            let rms = pipeline("rms")?;
            let rotate = pipeline("rotate_store")?;
            let attention = pipeline("attend")?;
            let shortlist = pipeline("shortlist")?;
            let weights = m
                .matrices
                .iter_mut()
                .map(|mat| upload_matrix(&d, mat))
                .collect();
            Ok(Self {
                queue: d.new_command_queue(),
                affine,
                qkv: pipeline("qkv4")?,
                swiglu: pipeline("swiglu4")?,
                shortlist,
                pairs: [floats(256), d.new_buffer(256 * 4, STORAGE)],
                embed_winner: pipeline("embed_winner")?,
                vectors: v,
                weights,
                projections,
                embed,
                rms,
                rotate,
                attention,
                x: floats(c.width),
                n: floats(c.width),
                q: floats(c.q()),
                k: floats(c.k()),
                v: floats(c.k()),
                a: floats(c.q()),
                g: floats(c.ff),
                u: floats(c.ff),
                logits: floats(c.vocab),
                kv: d.new_buffer(len as _, STORAGE),
            })
        })
    }
    fn submit(
        &self,
        m: &Model,
        input: Input<'_>,
        start: usize,
        output: Output,
        slot: usize,
    ) -> Flight<'_> {
        let pairs = &self.pairs[slot];
        let c = &m.c;
        let cmd = self.queue.new_command_buffer();
        let e = cmd.new_compute_command_encoder();
        let batch = match input {
            Input::Ids(ids) => {
                bind(e, &self.embed, &[&self.weights[m.embed], &self.x]);
                bytes(e, 2, ids);
                ids.len()
            }
            Input::Winner(previous) => {
                bind(
                    e,
                    &self.embed_winner,
                    &[&self.weights[m.embed], &self.x, previous],
                );
                1
            }
        };
        bytes(e, 3, &[m.matrices[m.embed].bits as u32]);
        e.dispatch_thread_groups(size(c.width.div_ceil(128), batch), size(64, 1));
        let rms_threads = (c.width / 4)
            .next_multiple_of(32)
            .min(320)
            .min(self.rms.max_total_threads_per_threadgroup() as usize);
        let rms = |id: usize| {
            bind(e, &self.rms, &[&self.x, &self.vectors[id], &self.n]);
            e.dispatch_thread_groups(size(batch, 1), size(rms_threads, 1));
        };
        let rows_per_group = DECODE_GROUPS * decode_rows(c.width);
        let decode_threads = DECODE_GROUPS * 32;
        // A prompt's last position uses the same reduction whether it comes
        // from the tail tile or is the only position left after a cache hit.
        let single_fused = batch == 1 && (!self.affine || output == Output::All);
        let project = |id: usize, x: &Buffer, y: &Buffer, mode: u32, aux: &Buffer, skip: usize| {
            let w = &m.matrices[id];
            let aligned = self.affine && w.bits == 4 && w.cols.is_multiple_of(512);
            let count = batch - skip;
            let (variant, rows, tile) =
                if output == Output::CacheOnly && batch == 32 && w.rows.is_multiple_of(32) {
                    (2, 32, 32)
                } else if count == 1 {
                    if w.bits == 8 {
                        (0, 4, 1)
                    } else if !w.rows.is_multiple_of(decode_rows(c.width))
                        || (aligned && output != Output::All)
                    {
                        (1, 4, 1)
                    } else {
                        (0, rows_per_group, 1)
                    }
                } else if aligned
                    && output == Output::All
                    && w.rows.is_multiple_of(decode_rows(c.width))
                {
                    (3, 8, 2)
                } else if w.bits == 4 && w.rows.is_multiple_of(8) {
                    (1, 8, 4)
                } else {
                    (1, 4, 4)
                };
            bind(
                e,
                &self.projections[id][variant],
                &[&self.weights[id], x, y, aux],
            );
            bytes(
                e,
                4,
                &[w.rows as u32, mode, skip as u32, (batch - skip) as u32],
            );
            e.dispatch_thread_groups(
                size(w.rows.div_ceil(rows), (batch - skip).div_ceil(tile)),
                size(
                    if variant == 0 && w.bits == 4 {
                        decode_threads
                    } else {
                        128
                    },
                    1,
                ),
            );
        };
        for (i, l) in m.layers.iter().enumerate() {
            rms(l.norm);
            // A mixed Q4/Q8 triple keeps the independent per-matrix kernels.
            if single_fused && l.qkv.iter().all(|&id| m.matrices[id].bits == 4) {
                let [q, k, v] = l.qkv.map(|id| &self.weights[id]);
                let [bq, bk, bv] = l.biases.unwrap_or([l.norm; 3]).map(|id| &self.vectors[id]);
                bind(
                    e,
                    &self.qkv,
                    &[q, k, v, &self.n, &self.q, &self.k, &self.v, bq, bk, bv],
                );
                bytes(e, 10, &[l.biases.is_some() as u32]);
                e.dispatch_thread_groups(
                    size((c.q() + 2 * c.k()) / rows_per_group, 1),
                    size(decode_threads, 1),
                );
            } else {
                for (j, dst) in [&self.q, &self.k, &self.v].into_iter().enumerate() {
                    let bias = l.biases.map(|a| &self.vectors[a[j]]);
                    project(
                        l.qkv[j],
                        &self.n,
                        dst,
                        if bias.is_some() { 2 } else { 0 },
                        bias.unwrap_or(&self.n),
                        0,
                    );
                }
            }
            let args = [start as u32, i as u32, l.qk_norm.is_some() as u32, 0];
            bind(e, &self.rotate, &[&self.q, &self.k, &self.v, &self.kv]);
            bytes(e, 4, &args);
            for (j, id) in l.qk_norm.unwrap_or([l.norm; 2]).into_iter().enumerate() {
                e.set_buffer(5 + j as u64, Some(&self.vectors[id]), 0);
            }
            e.dispatch_thread_groups(size(c.heads + c.kv * 2, batch), size(32, 1));
            bind(e, &self.attention, &[&self.q, &self.kv, &self.a]);
            bytes(e, 3, &args);
            e.dispatch_thread_groups(size(c.heads, batch), size(256, 1));
            project(l.o, &self.a, &self.x, 1, &self.a, 0);
            rms(l.post);
            let Mlp::Dense([gate, up, down]) = l.mlp else {
                unreachable!()
            };
            if single_fused && m.matrices[gate].bits == 4 && m.matrices[up].bits == 4 {
                bind(
                    e,
                    &self.swiglu,
                    &[&self.weights[gate], &self.weights[up], &self.n, &self.u],
                );
                e.dispatch_thread_groups(
                    size(c.ff / (rows_per_group / 2), 1),
                    size(decode_threads, 1),
                );
            } else {
                project(gate, &self.n, &self.g, 0, &self.n, 0);
                project(up, &self.n, &self.u, 3, &self.g, 0);
            }
            project(down, &self.u, &self.x, 1, &self.u, 0);
        }
        let skip = match output {
            Output::All => 0,
            Output::Last => batch - 1,
            Output::CacheOnly => batch,
        };
        if output != Output::CacheOnly {
            rms(m.norm);
            project(m.output, &self.n, &self.logits, 0, &self.n, skip);
            bind(e, &self.shortlist, &[&self.logits, pairs]);
            bytes(e, 2, &[c.vocab as u32]);
            e.dispatch_thread_groups(size(128, batch - skip), size(32, 1));
        }
        e.end_encoding();
        cmd.commit();
        Flight {
            cmd: cmd.to_owned(),
            pairs,
            count: batch - skip,
            vocab: c.vocab,
        }
    }
}
impl Backend for Apple {
    fn kv(&mut self) -> &mut [u8] {
        // Forward and greedy drain all commands before returning the backend.
        unsafe {
            std::slice::from_raw_parts_mut(self.kv.contents().cast(), self.kv.length() as usize)
        }
    }
    fn forward(
        &mut self,
        m: &Model,
        ids: &[u32],
        start: usize,
        output: Output,
    ) -> Result<Vec<u32>> {
        autoreleasepool(|| self.submit(m, Input::Ids(ids), start, output, 0).read())
    }
    fn greedy(
        &mut self,
        m: &Model,
        first: u32,
        start: usize,
        steps: usize,
        emit: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<usize> {
        let mut pending = None;
        for i in 0..steps {
            let input = if i == 0 {
                Input::Ids(std::slice::from_ref(&first))
            } else {
                Input::Winner(&self.pairs[(i - 1) % 2])
            };
            // The serial queue makes the previous shortlist visible to the
            // next embedding. Only the CPU's token handling overlaps execution.
            let next = autoreleasepool(|| self.submit(m, input, start + i, Output::All, i % 2));
            if let Some(previous) = pending.replace(next)
                && !emit(previous.read()?[0])?
            {
                return Ok(i + 1);
            }
        }
        if let Some(last) = pending {
            emit(last.read()?[0])?;
        }
        Ok(steps)
    }
}

#[cfg(test)]
mod quality;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_projection_variants_match_unpacked_f32() -> Result<()> {
        check_projections::<128>()?;
        check_projections::<2560>()
    }

    fn check_projections<const WIDTH: usize>() -> Result<()> {
        let Some(device) = Device::system_default() else {
            return Ok(());
        };
        let c = serde_json::from_value(serde_json::json!({
            "model_type":"llama","hidden_size":WIDTH,"intermediate_size":WIDTH,"head_dim":64,
            "num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":1,
            "vocab_size":64,"max_position_embeddings":64,"rms_norm_eps":0.00001,"hidden_act":"silu"
        }))?;
        let matrices = [4usize, 8].map(|bits| {
            let mut words = vec![];
            for g in 0..WIDTH as u32 {
                let sign = if g % 3 == 0 { -1.0 } else { 1.0 };
                let scale = half::f16::from_f32(sign / ((1u32 << bits) - 1) as f32).to_bits();
                words.push(
                    u32::from(scale)
                        | (u32::from(half::f16::from_f32(-0.5 * sign).to_bits()) << 16),
                );
                for idx in 0..2 * bits {
                    words.push((g * 137 + idx as u32).wrapping_mul(2654435761));
                }
            }
            Matrix {
                rows: 64,
                cols: WIDTH,
                bits,
                words,
            }
        });
        let mut m = Model {
            c,
            matrices: matrices.to_vec(),
            layers: vec![],
            vectors: vec![],
            embed: 0,
            output: 0,
            norm: 0,
            fingerprint: blake3::hash(b"test"),
            report: vec![],
        };
        let backend = Apple::new(&mut m, 4096, false)?;
        let x = (0..BATCH * WIDTH)
            .map(|i| ((i * 71 % 199) as f32 - 99.0) / 100.0)
            .collect::<Vec<_>>();
        let input = device.new_buffer_with_data(
            x.as_ptr().cast(),
            std::mem::size_of_val(x.as_slice()) as _,
            STORAGE,
        );
        for (id, matrix) in matrices.iter().enumerate() {
            let rows = (0..64).map(|i| matrix.unpack(i)).collect::<Vec<_>>();
            for (p, tile) in [1, 4, 32, 2].into_iter().enumerate() {
                if tile == 2 && !(backend.affine && matrix.bits == 4) {
                    continue;
                }
                autoreleasepool(|| -> Result<()> {
                    let cmd = backend.queue.new_command_buffer();
                    let e = cmd.new_compute_command_encoder();
                    bind(
                        e,
                        &backend.projections[id][p],
                        &[&backend.weights[id], &input, &backend.logits, &input],
                    );
                    bytes(e, 4, &[64, 0, 0, BATCH as u32]);
                    let single_q4 = matrix.bits == 4 && tile == 1;
                    let group_rows = if single_q4 {
                        DECODE_GROUPS * decode_rows(m.c.width)
                    } else if tile == 32 {
                        32
                    } else if matrix.bits == 4 {
                        8
                    } else {
                        4
                    };
                    e.dispatch_thread_groups(
                        size(64 / group_rows, if single_q4 { 1 } else { BATCH / tile }),
                        size(if single_q4 { DECODE_GROUPS * 32 } else { 128 }, 1),
                    );
                    e.end_encoding();
                    cmd.commit();
                    cmd.wait_until_completed();
                    ensure!(
                        cmd.status() == MTLCommandBufferStatus::Completed,
                        "projection test failed"
                    );
                    let count = if single_q4 { 1 } else { BATCH };
                    // The command has finished writing 64 rows per active token.
                    let out = unsafe {
                        std::slice::from_raw_parts(
                            backend.logits.contents().cast::<f32>(),
                            64 * count,
                        )
                    };
                    for (token, activation) in
                        x.as_chunks::<WIDTH>().0.iter().take(count).enumerate()
                    {
                        for (row, w) in rows.iter().enumerate() {
                            let want: f64 = w
                                .iter()
                                .zip(activation)
                                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                                .sum();
                            let got = f64::from(out[token * 64 + row]);
                            assert!(
                                (want - got).abs() < 0.0001,
                                "Q{} tile {tile}, token {token}, row {row}: {got} vs {want}",
                                matrix.bits
                            );
                        }
                    }
                    Ok(())
                })?;
            }
        }
        Ok(())
    }

    // Each position of a causal batch must match the corresponding decode
    // step, including when the singleton uses fused QKV and SwiGLU.
    #[test]
    fn fused_decode_matches_batched_logits_and_kv_bit_for_bit() -> Result<()> {
        use crate::model::{Config, Layer};
        if Device::system_default().is_none() {
            return Ok(());
        }
        // Qwen2 biases, Qwen3 head norms, mixed fallback and an odd vocabulary.
        // 320 and 576 exercise tail words in the SIMD loop.
        for (width, vocab, bias, mixed, strict) in [
            (320, 68, true, false, false),
            (2048, 68, false, false, false),
            (2048, 72, false, false, true),
            (2048, 72, true, true, false),
            (320, 67, false, true, false),
        ] {
            let c: Config = serde_json::from_value(serde_json::json!({
                "model_type": if bias {"qwen2"} else {"qwen3"},
                "hidden_size":width,"intermediate_size":576,"head_dim":64,
                "num_attention_heads":6,"num_key_value_heads":2,"num_hidden_layers":1,
                "vocab_size":vocab,"max_position_embeddings":64,"rms_norm_eps":0.00001,"hidden_act":"silu"
            }))?;
            let stride = c.kv_stride();
            let mut matrices = vec![];
            let mut add = |rows: usize, cols: usize, bits: usize| {
                let id = matrices.len();
                let mut words = vec![];
                for g in 0..rows * cols / 64 {
                    let step = (1. + (g % 13) as f32 / 16.) / ((1 << bits) as f32 * 16.);
                    let scale = if g % 2 == 0 { step } else { -step };
                    let offset = -scale * ((1 << bits) as f32 / 2.);
                    words.push(
                        u32::from(half::f16::from_f32(scale).to_bits())
                            | (u32::from(half::f16::from_f32(offset).to_bits()) << 16),
                    );
                    for i in 0..2 * bits {
                        words.push(((g * 17 + i + id * 57) as u32).wrapping_mul(2654435761));
                    }
                }
                matrices.push(Matrix {
                    rows,
                    cols,
                    bits,
                    words,
                });
                id
            };
            let alt = if mixed { 8 } else { 4 };
            let embed = add(vocab, width, 4);
            let layer = Layer {
                norm: 0,
                post: 0,
                qkv: [
                    add(c.q(), width, 4),
                    add(c.k(), width, alt),
                    add(c.k(), width, 4),
                ],
                biases: bias.then_some([1, 2, 3]),
                qk_norm: (!bias).then_some([4, 5]),
                o: add(width, c.q(), 4),
                mlp: Mlp::Dense([
                    add(c.ff, width, 4),
                    add(c.ff, width, alt),
                    add(width, c.ff, 4),
                ]),
            };
            let vectors = vec![
                vec![1.; width],
                vec![0.1; c.q()],
                vec![-0.2; c.k()],
                vec![0.3; c.k()],
                vec![1.1; 64],
                vec![0.9; 64],
            ];
            let mut m = Model {
                c,
                matrices,
                layers: vec![layer],
                vectors,
                embed,
                output: embed,
                norm: 0,
                fingerprint: blake3::hash(b"test"),
                report: vec![],
            };
            let mut backend = Apple::new(&mut m, 4 * stride, strict)?;
            assert_eq!(backend.affine, width == 2048 && !strict);
            let logits = |b: &Apple, count: usize| {
                // Both command buffers complete before the shared logits are read.
                unsafe {
                    std::slice::from_raw_parts(b.logits.contents().cast::<u32>(), count * vocab)
                        .to_vec()
                }
            };
            let ids = [3, 11, 23, 1];
            let batched = backend.forward(&m, &ids, 0, Output::All)?;
            let expected = logits(&backend, 4);
            let kv = backend.kv().to_vec();
            backend.kv().fill(0);
            backend.forward(&m, &ids[..3], 0, Output::All)?;
            assert_eq!(logits(&backend, 3), &expected[..3 * vocab]);
            assert_eq!(&backend.kv()[..3 * stride], &kv[..3 * stride]);
            backend.kv().fill(0);
            for (pos, id) in ids.iter().enumerate() {
                let token = backend.forward(&m, &[*id], pos, Output::All)?;
                assert_eq!(
                    logits(&backend, 1),
                    &expected[pos * vocab..(pos + 1) * vocab]
                );
                assert_eq!(token[0], batched[pos]);
            }
            assert_eq!(backend.kv(), kv);

            // Prompt tails must agree after a cache hit, even when only
            // one token is left to evaluate.
            backend.kv().fill(0);
            backend.forward(&m, &ids, 0, Output::Last)?;
            let expected_last = logits(&backend, 1);
            let prompt_kv = backend.kv().to_vec();
            backend.kv().fill(0);
            backend.forward(&m, &ids[..3], 0, Output::Last)?;
            backend.forward(&m, &ids[3..], 3, Output::Last)?;
            assert_eq!(logits(&backend, 1), expected_last);
            assert_eq!(backend.kv(), prompt_kv);

            // Chain real greedy decisions and compare the resulting KV with
            // four synchronous calls. Interrupt the queue before reusing it.
            let mut reference = Vec::new();
            let mut id = ids[0];
            for i in 0..4 {
                id = backend.forward(&m, &[id], i, Output::All)?[0];
                reference.push(id);
            }
            let expected_kv = backend.kv().to_vec();
            assert!(
                backend
                    .greedy(&m, ids[0], 0, 4, &mut |_| anyhow::bail!("cancelled"))
                    .is_err()
            );
            assert_eq!(backend.greedy(&m, ids[0], 0, 4, &mut |_| Ok(false))?, 2);
            backend.kv().fill(0);
            let mut actual = vec![];
            let submitted = backend.greedy(&m, ids[0], 0, 4, &mut |id| {
                actual.push(id);
                Ok(true)
            })?;
            assert_eq!(submitted, 4);
            assert_eq!(actual, reference);
            assert_eq!(backend.kv(), expected_kv);
        }
        Ok(())
    }
}
