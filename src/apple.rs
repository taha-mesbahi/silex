//! Resident models run in one command buffer. Streamed layers reuse fenced slots.
mod experts;
mod neural;
mod selftest;
mod staging;
use crate::Output;
use crate::memory::Plan;
use crate::{
    BATCH, Backend, PREFILL,
    model::{Mlp, Model},
    prompt_page,
    weights::Matrix,
};
use anyhow::{Result, anyhow, ensure};
use metal::*;
use objc::rc::autoreleasepool;
use rayon::prelude::*;
use std::collections::{BTreeSet, HashMap, VecDeque};

const STORAGE: MTLResourceOptions = MTLResourceOptions::StorageModeShared;
type Pipeline = ComputePipelineState;
pub struct Apple {
    queue: CommandQueue,
    vectors: Vec<Buffer>,
    weights: Vec<Buffer>,
    stream_start: usize,
    prompt_batch: usize,
    experts: Option<experts::Banks>,
    neural: Option<neural::Neural>,
    /// The 8 by 8 tiles passed the startup check on this GPU.
    tiled: bool,
    projections: Vec<[Pipeline; 6]>,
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
    kv_bytes: usize,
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
        include_str!("kernels.metal").replace("// SHARED\n", include_str!("apple/shared.metal"))
    );
    let shapes = m
        .matrices
        .iter()
        .map(|w| (w.bits, w.cols))
        .collect::<BTreeSet<_>>();
    for (bits, n) in shapes {
        // Keep 32- and 64-position kernels separate. Otherwise the compiler
        // reserves registers for the wider tile on short prompts too.
        for positions in [32, 64] {
            if positions == 64 && bits != 4 {
                continue;
            }
            let blocks = positions / 8;
            let prefill = if bits == 4 {
                format!(
                    "threadgroup float scratch[4*64];\n    prefill4<{n},{blocks}>(w,x,y,aux,args,group,lane,simd,scratch);"
                )
            } else {
                format!(
                    "threadgroup float tile[32*64], result[32*32];\n    prefill<{bits},{n}>(w,x,y,aux,args,group,lane,simd,tile,result);"
                )
            };
            code += &format!(
                r#"
kernel void pre_{bits}_{n}_{positions}(device const uint *w [[buffer(0)]],device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]],device const float *aux [[buffer(3)]],constant uint4 &args [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]){{
    {prefill}
}}
"#
            );
        }
        for tile in [1, 2, 4, 0] {
            if tile == 0 && bits != 4 {
                continue;
            }
            if tile == 2 && !(affine && bits == 4 && n % 512 == 0) {
                continue;
            }
            let body = if bits == 4 && tile == 1 {
                format!("decode<{n}>(w,x,y,aux,args,group.x,lane,simd);")
            } else if tile == 0 {
                format!("decode<{n},false>(w,x,y,aux,args,group.x,lane,simd);")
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

/// The 8 by 8 tiles need an Apple7 GPU, from the M1 on. A virtual GPU can
/// compile them and still return wrong numbers.
fn tiles_work(
    d: &DeviceRef,
    queue: &CommandQueueRef,
    m: &Model,
    projections: &[[Pipeline; 6]],
    batch: usize,
) -> bool {
    if !d.supports_family(MTLGPUFamily::Apple7) {
        return false;
    }
    let check = selftest::SelfTest::new(d, queue, batch);
    let mut seen = BTreeSet::new();
    for (w, kernels) in m.matrices.iter().zip(projections) {
        if !seen.insert((w.bits, w.cols)) {
            continue;
        }
        let pages = [(&kernels[2], BATCH), (&kernels[4], PREFILL)];
        // Q8 has a single page size, stored twice.
        let pages = if w.bits == 4 { pages } else { [pages[0]; 2] };
        if let Err(e) = check.tiles(w.bits, w.cols, pages) {
            eprintln!("fast prompt kernels unavailable, using basic ones: {e}");
            return false;
        }
    }
    true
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
    #[cfg(test)]
    pub fn new(m: &mut Model, len: usize, strict: bool) -> Result<Self> {
        Self::build(m, len, strict, 0, 0)
    }
    pub fn planned(m: &mut Model, plan: &Plan, strict: bool) -> Result<Self> {
        Self::build(
            m,
            plan.kv_bytes,
            strict,
            plan.streamed_layers,
            plan.expert_slots_per_layer,
        )
    }
    fn build(
        m: &mut Model,
        len: usize,
        strict: bool,
        streamed: usize,
        slots: usize,
    ) -> Result<Self> {
        let affine =
            !strict && m.c.num_experts == 0 && m.c.width >= 2048 && m.c.width.is_multiple_of(512);
        autoreleasepool(|| {
            let d = Device::system_default().ok_or_else(|| anyhow!("no Metal device"))?;
            let options = CompileOptions::new();
            options.set_fast_math_enabled(false);
            let mut msl = source(m, affine);
            if slots > 0 {
                msl += &experts::source(&m.c);
            }
            let lib = d
                .new_library_with_source(&msl, &options)
                .map_err(|e| anyhow!("{e}"))?;
            let pipeline = |name: &str| -> Result<Pipeline> {
                let f = lib.get_function(name, None).map_err(|e| anyhow!("{e}"))?;
                let p = d
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(|e| anyhow!("{e}"))?;
                ensure!(p.thread_execution_width() == 32, "expected 32 lanes");
                ensure!(
                    p.max_total_threads_per_threadgroup() >= 128,
                    "{name} needs 128 threads"
                );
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
                    let pre32 = pipeline(&format!("pre_{}_{}_32", w.bits, w.cols))?;
                    let pre64 = if w.bits == 4 {
                        pipeline(&format!("pre_{}_{}_64", w.bits, w.cols))?
                    } else {
                        pre32.clone()
                    };
                    let last = if w.bits == 4 {
                        pipeline(&format!("{name}_0"))?
                    } else {
                        tile4.clone()
                    };
                    compiled.insert(
                        name.clone(),
                        [
                            pipeline(&format!("{name}_1"))?,
                            tile4,
                            pre32,
                            verify,
                            pre64,
                            last,
                        ],
                    );
                }
                projections.push(compiled[&name].clone());
                ensure!(
                    w.bytes() <= d.max_buffer_length() as usize,
                    "weight exceeds device buffer limit"
                );
            }
            let c = &m.c;
            let prompt_batch = if slots == 0 && m.matrices.iter().all(|w| w.bits == 4) {
                PREFILL
            } else {
                BATCH
            };
            let active = |n| d.new_buffer((prompt_batch * n * 4usize) as _, STORAGE);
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
            let stream_start = c.depth - streamed;
            ensure!(
                (len + neural::KV_PADDING * c.kv_stride()) as u64 <= d.max_buffer_length(),
                "active KV exceeds Metal buffer limit"
            );
            let experts = if slots == 0 {
                None
            } else {
                Some(experts::Banks::new(&d, m, slots, &pipeline)?)
            };
            let queue = d.new_command_queue();
            let tiled = tiles_work(&d, &queue, m, &projections, prompt_batch);
            let neural = if strict {
                None
            } else {
                neural::Neural::new(&d, &queue, m, &attention, prompt_batch)
            };
            let padding = if neural.is_some() {
                neural::KV_PADDING * m.c.kv_stride()
            } else {
                0
            };
            let weights = staging::allocate(&d, m, stream_start)?;
            let c = &m.c;
            Ok(Self {
                queue,
                neural,
                tiled,
                stream_start,
                prompt_batch,
                experts,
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
                x: active(c.width),
                n: active(c.width),
                q: active(c.q()),
                k: active(c.k()),
                v: active(c.k()),
                a: active(c.q()),
                g: active(c.ff.max(1)),
                u: active(c.ff.max(1)),
                logits: floats(c.vocab),
                kv: d.new_buffer((len + padding) as _, STORAGE),
                kv_bytes: len,
            })
        })
    }
    /// Weights move through shared slots, so passes cannot overlap.
    fn staged(&self, m: &Model) -> bool {
        self.stream_start < m.c.depth || self.experts.as_ref().is_some_and(|e| e.paged)
    }
    /// Expert slots may hold less than a full page.
    fn page_limit(&self) -> usize {
        self.experts
            .as_ref()
            .map_or(self.prompt_batch, |banks| banks.max_batch)
    }
    fn submit(
        &self,
        m: &Model,
        input: Input<'_>,
        start: usize,
        output: Output,
        slot: usize,
    ) -> Result<Flight<'_>> {
        let pairs = &self.pairs[slot];
        let c = &m.c;
        let mut cmd = self.queue.new_command_buffer();
        let mut e = cmd.new_compute_command_encoder();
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
        let rms = |e: &ComputeCommandEncoderRef, id: usize| {
            bind(e, &self.rms, &[&self.x, &self.vectors[id], &self.n]);
            e.dispatch_thread_groups(size(batch, 1), size(rms_threads, 1));
        };
        let rows_per_group = DECODE_GROUPS * decode_rows(c.width);
        let decode_threads = DECODE_GROUPS * 32;
        // A prompt's last position uses the same reduction whether it comes
        // from the tail tile or is the only position left after a cache hit.
        let neural = self.neural.as_ref().filter(|_| output != Output::All);
        let single_fused =
            batch == 1 && neural.is_none() && (!self.affine || output == Output::All);
        let split = |e: &ComputeCommandEncoderRef, x: &Buffer, ids: &[usize]| {
            if let Some(neural) = neural
                && let Some(&id) = ids
                    .iter()
                    .find(|&&id| neural::Neural::handles(&m.matrices[id]))
            {
                neural.split(e, x, m.matrices[id].cols, batch);
            }
        };
        let project = |e: &ComputeCommandEncoderRef,
                       id: usize,
                       x: &Buffer,
                       y: &Buffer,
                       mode: u32,
                       aux: &Buffer,
                       skip: usize| {
            let w = &m.matrices[id];
            // The vocabulary projection reads one position and keeps its kernel.
            if let Some(neural) = neural
                && id != m.output
                && neural::Neural::handles(w)
            {
                neural.project(e, &self.weights[id], w, y, mode, aux, batch);
                return;
            }
            let aligned = self.affine && w.bits == 4 && w.cols.is_multiple_of(512);
            let count = batch - skip;
            let (variant, rows, tile) = if self.tiled
                && self.experts.is_none()
                && output == Output::CacheOnly
                && (batch == 32 || batch == PREFILL)
                && w.rows.is_multiple_of(32)
            {
                (if batch == PREFILL { 4 } else { 2 }, 32, batch)
            } else if count == 1 {
                if w.bits == 8 {
                    (0, 4, 1)
                } else if !w.rows.is_multiple_of(decode_rows(c.width)) {
                    (1, 4, 1)
                } else if aligned && output != Output::All {
                    // The vocabulary projection consumes only the last row,
                    // retaining the prompt's strict per-word reduction.
                    (5, rows_per_group, 1)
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
                    if (variant == 0 || variant == 5) && w.bits == 4 {
                        decode_threads
                    } else {
                        128
                    },
                    1,
                ),
            );
        };
        let mut previous: Option<Flight<'_>> = None;
        for (i, l) in m.layers.iter().enumerate() {
            if i >= self.stream_start {
                e.end_encoding();
                cmd.commit();
                let in_flight = Flight {
                    cmd: cmd.to_owned(),
                    pairs,
                    count: 0,
                    vocab: c.vocab,
                };
                // The GPU now reads the other slot. Fence this slot's last
                // reader before writing, even if a command failed.
                if let Some(older) = previous.replace(in_flight) {
                    older.read()?;
                }
                staging::load(m, &self.weights, i)?;
                cmd = self.queue.new_command_buffer();
                e = cmd.new_compute_command_encoder();
            }
            rms(e, l.norm);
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
                split(e, &self.n, &l.qkv);
                for (j, dst) in [&self.q, &self.k, &self.v].into_iter().enumerate() {
                    let bias = l.biases.map(|a| &self.vectors[a[j]]);
                    project(
                        e,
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
            // Nothing consumes the final block's output on a KV-only page.
            if output == Output::CacheOnly && i + 1 == c.depth {
                break;
            }
            let near = if neural.is_some() {
                neural::FAR.saturating_sub(start).min(batch)
            } else {
                batch
            };
            if near > 0 {
                bind(e, &self.attention, &[&self.q, &self.kv, &self.a]);
                bytes(e, 3, &args);
                e.dispatch_thread_groups(size(c.heads, near), size(256, 1));
            }
            if let Some(neural) = neural
                && near < batch
            {
                neural.attend(e, [&self.q, &self.kv, &self.a], start, i, near, batch);
            }
            split(e, &self.a, &[l.o]);
            project(e, l.o, &self.a, &self.x, 1, &self.a, 0);
            rms(e, l.post);
            if let Mlp::Sparse(bank) = &l.mlp {
                let banks = self.experts.as_ref().unwrap();
                banks.route(e, &self.n, i, batch);
                if banks.paged {
                    e.end_encoding();
                    cmd.commit();
                    Flight {
                        cmd: cmd.to_owned(),
                        pairs,
                        count: 0,
                        vocab: c.vocab,
                    }
                    .read()?;
                    banks.prepare(bank, i, batch)?;
                    cmd = self.queue.new_command_buffer();
                    e = cmd.new_compute_command_encoder();
                }
                banks.execute(e, &self.n, &self.x, i, batch);
                continue;
            }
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
                split(e, &self.n, &[gate, up]);
                project(e, gate, &self.n, &self.g, 0, &self.n, 0);
                project(e, up, &self.n, &self.u, 3, &self.g, 0);
            }
            split(e, &self.u, &[down]);
            project(e, down, &self.u, &self.x, 1, &self.u, 0);
        }
        let skip = match output {
            Output::All => 0,
            Output::Last => batch - 1,
            Output::CacheOnly => batch,
        };
        if output != Output::CacheOnly {
            rms(e, m.norm);
            project(e, m.output, &self.n, &self.logits, 0, &self.n, skip);
            bind(e, &self.shortlist, &[&self.logits, pairs]);
            bytes(e, 2, &[c.vocab as u32]);
            e.dispatch_thread_groups(size(128, batch - skip), size(32, 1));
        }
        e.end_encoding();
        cmd.commit();
        let tail = Flight {
            cmd: cmd.to_owned(),
            pairs,
            count: batch - skip,
            vocab: c.vocab,
        };
        if let Some(older) = previous {
            older.read()?;
        }
        Ok(tail)
    }
}
impl Backend for Apple {
    fn prompt_kernel(&self) -> &'static str {
        if self.neural.is_some() {
            "neural"
        } else if self.tiled {
            "simd"
        } else {
            "basic"
        }
    }
    fn expert_cache(&self) -> Option<(u64, u64)> {
        self.experts
            .as_ref()
            .filter(|b| b.paged)
            .map(|banks| banks.totals())
    }
    fn prompt_batch(&self) -> usize {
        self.prompt_batch
    }
    fn kv(&mut self) -> &mut [u8] {
        // Forward and greedy drain all commands before returning the backend.
        unsafe { std::slice::from_raw_parts_mut(self.kv.contents().cast(), self.kv_bytes) }
    }
    fn logits(&self, vocab: usize) -> &[f32] {
        // Every pass has completed, and a new one needs a mutable borrow.
        unsafe { std::slice::from_raw_parts(self.logits.contents().cast(), vocab) }
    }
    fn forward(
        &mut self,
        m: &Model,
        ids: &[u32],
        start: usize,
        output: Output,
    ) -> Result<Vec<u32>> {
        let limit = self.page_limit();
        if ids.len() <= limit {
            return autoreleasepool(|| self.submit(m, Input::Ids(ids), start, output, 0)?.read());
        }
        let mut predictions = vec![];
        for (i, chunk) in ids.chunks(limit).enumerate() {
            let offset = i * limit;
            let mode = if output == Output::Last && offset + chunk.len() < ids.len() {
                Output::CacheOnly
            } else {
                output
            };
            predictions.extend(autoreleasepool(|| {
                self.submit(m, Input::Ids(chunk), start + offset, mode, 0)?
                    .read()
            })?);
        }
        Ok(predictions)
    }
    fn prefill(
        &mut self,
        m: &Model,
        ids: &[u32],
        start: usize,
        live: &mut dyn FnMut() -> bool,
    ) -> Result<u32> {
        // Staged weights are rewritten between passes, so they cannot queue.
        let queue = if self.staged(m) { 0 } else { 2 };
        let limit = self.page_limit();
        // Neural tiles give a position the same bits in any page. The SIMD
        // kernels need a short last page to keep one reduction order.
        let tail = if self.neural.is_some() {
            limit
        } else {
            BATCH.min(limit)
        };
        let mut flights = VecDeque::new();
        let mut done = 0;
        while ids.len() - done > tail {
            let page = prompt_page(ids.len() - done, self.prompt_batch).min(limit);
            let input = Input::Ids(&ids[done..done + page]);
            flights.push_back(autoreleasepool(|| {
                self.submit(m, input, start + done, Output::CacheOnly, 0)
            })?);
            done += page;
            // Waiting for every page would let the GPU clock drop in between.
            while flights.len() > queue
                && let Some(oldest) = flights.pop_front()
            {
                oldest.read()?;
            }
            ensure!(live(), "cancelled");
        }
        let last = autoreleasepool(|| {
            self.submit(m, Input::Ids(&ids[done..]), start + done, Output::Last, 0)
        })?;
        for page in flights {
            page.read()?;
        }
        Ok(last.read()?[0])
    }
    fn greedy(
        &mut self,
        m: &Model,
        first: u32,
        start: usize,
        steps: usize,
        emit: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<usize> {
        if self.staged(m) {
            // Staging is shared between tokens. Drain one pass before reuse.
            let mut id = first;
            for step in 0..steps {
                id = self.forward(m, &[id], start + step, Output::All)?[0];
                if !emit(id)? {
                    return Ok(step + 1);
                }
            }
            return Ok(steps);
        }
        let mut pending = None;
        for i in 0..steps {
            let input = if i == 0 {
                Input::Ids(std::slice::from_ref(&first))
            } else {
                Input::Winner(&self.pairs[(i - 1) % 2])
            };
            // The serial queue makes the previous shortlist visible to the
            // next embedding. Only the CPU's token handling overlaps execution.
            let next = autoreleasepool(|| self.submit(m, input, start + i, Output::All, i % 2))?;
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
mod tests;
