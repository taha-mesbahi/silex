//! Prompt projections and attention on the matrix units of Apple10 GPUs. Each
//! start checks the kernels and falls back to SIMD on a mismatch.
use super::selftest::SelfTest;
use super::*;
use crate::model::Config;
use objc::{msg_send, sel, sel_impl};

const FAMILY_APPLE10: i64 = 1010;
const METAL_4: u64 = 4 << 16;
/// Four SIMD groups of 16 rows.
pub(super) const ROWS: usize = 64;
pub(super) const WIDE: usize = 32;
pub(super) const NARROW: usize = 16;
/// KV slots per attention step. The last step can read past the context.
const CHUNK: usize = 64;
/// Prompt positions per attention tile.
const QUERIES: usize = 16;
pub(super) const KV_PADDING: usize = CHUNK - 1;
/// Positions before this one have a short history and keep the SIMD kernel.
/// The limit is absolute, so page boundaries cannot change a result.
pub(super) const FAR: usize = 64;

pub(super) struct Kernels {
    split: Pipeline,
    pub wide: Pipeline,
    pub narrow: Pipeline,
}
pub(super) struct Neural {
    pub planes: Buffer,
    pub kernels: HashMap<usize, Kernels>,
    queries: Pipeline,
    attention: Pipeline,
    heads: usize,
}

fn source(c: &Config, widths: &BTreeSet<usize>, batch: usize) -> String {
    // Constants, not macros: short names would leak into the system headers.
    let constants: String = [
        ("BATCH", batch),
        ("CHUNK", CHUNK),
        ("QUERIES", QUERIES),
        ("D", c.dim()),
        ("QH", c.heads),
        ("KH", c.kv),
        ("L", c.depth),
    ]
    .map(|(name, value)| format!("constexpr constant uint {name}={value};\n"))
    .concat();
    let mut code = include_str!("neural.metal")
        .replace("// SHARED\n", &(constants + include_str!("shared.metal")));
    let mut split = |name: &str, n: usize, group: usize| {
        code += &format!(
            r#"
kernel void {name}(device const float *x [[buffer(0)]],device half *p [[buffer(1)]],
    uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {{
    split<{n},{group}>(x,p,group,lane);
}}
"#
        );
    };
    split("split_queries", c.q(), c.dim());
    for &n in widths {
        split(&format!("split_{n}"), n, 64);
    }
    for n in widths {
        for p in [WIDE, NARROW] {
            code += &format!(
                r#"
kernel void matrix_{n}_{p}(device uint *w [[buffer(0)]],device half *p [[buffer(1)]],
    device float *y [[buffer(2)]],device const float *aux [[buffer(3)]],constant uint4 &args [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],uint simd [[simdgroup_index_in_threadgroup]]) {{
    multiply_tile<{n},{p}>(w,p,y,aux,args,group,simd);
}}
"#
            );
        }
    }
    code
}

pub(super) fn supported(d: &DeviceRef) -> bool {
    unsafe { msg_send![d, supportsFamily: FAMILY_APPLE10] }
}

impl Neural {
    /// Returns `None` when the GPU, the OS or the self-test rules this path out.
    pub(super) fn new(
        d: &DeviceRef,
        queue: &CommandQueueRef,
        m: &Model,
        simd_attention: &Pipeline,
        batch: usize,
    ) -> Option<Self> {
        let widths = m
            .layers
            .iter()
            .flat_map(|l| {
                let mlp = match l.mlp {
                    Mlp::Dense(ids) => ids.to_vec(),
                    Mlp::Sparse(_) => vec![],
                };
                l.qkv.into_iter().chain([l.o]).chain(mlp)
            })
            .map(|id| &m.matrices[id])
            .filter(|w| Self::handles(w))
            .map(|w| w.cols)
            .collect::<BTreeSet<_>>();
        if widths.is_empty() || !supported(d) {
            return None;
        }
        match Self::build(d, queue, &m.c, &widths, simd_attention, batch) {
            Ok(neural) => Some(neural),
            Err(e) => {
                let reason = e.to_string();
                let line = reason
                    .lines()
                    .find(|line| line.contains("error:"))
                    .or(reason.lines().next())
                    .unwrap_or_default();
                eprintln!("neural prompt kernels unavailable, using SIMD: {line}");
                None
            }
        }
    }
    fn build(
        d: &DeviceRef,
        queue: &CommandQueueRef,
        c: &Config,
        widths: &BTreeSet<usize>,
        simd_attention: &Pipeline,
        batch: usize,
    ) -> Result<Self> {
        let options = CompileOptions::new();
        options.set_fast_math_enabled(false);
        // The bindings predate Metal 4. The property takes the raw version.
        let raw: &CompileOptionsRef = &options;
        let () = unsafe { msg_send![raw, setLanguageVersion: METAL_4] };
        let lib = d
            .new_library_with_source(&source(c, widths, batch), &options)
            .map_err(|e| anyhow!("{e}"))?;
        let pipeline = |name: String| -> Result<Pipeline> {
            let f = lib.get_function(&name, None).map_err(|e| anyhow!("{e}"))?;
            let p = d
                .new_compute_pipeline_state_with_function(&f)
                .map_err(|e| anyhow!("{e}"))?;
            ensure!(p.thread_execution_width() == 32, "expected 32 lanes");
            Ok(p)
        };
        let kernels = widths
            .iter()
            .map(|&n| {
                Ok((
                    n,
                    Kernels {
                        split: pipeline(format!("split_{n}"))?,
                        wide: pipeline(format!("matrix_{n}_{WIDE}"))?,
                        narrow: pipeline(format!("matrix_{n}_{NARROW}"))?,
                    },
                ))
            })
            .collect::<Result<_>>()?;
        let widest = widths.last().copied().unwrap_or(0).max(c.q());
        let neural = Self {
            planes: d.new_buffer((batch * widest * 33 / 8) as u64, STORAGE),
            kernels,
            queries: pipeline("split_queries".into())?,
            attention: pipeline("attend".into())?,
            heads: c.heads,
        };
        let check = SelfTest::new(d, queue, batch);
        for &n in widths {
            check.projection(&neural, n)?;
        }
        check.attention(&neural, c, simd_attention)?;
        Ok(neural)
    }
    pub(super) fn handles(w: &Matrix) -> bool {
        w.bits == 4 && w.rows.is_multiple_of(ROWS)
    }
    /// Split one activation buffer. Projections of the same input share it.
    pub(super) fn split(
        &self,
        e: &ComputeCommandEncoderRef,
        x: &Buffer,
        cols: usize,
        batch: usize,
    ) {
        bind(e, &self.kernels[&cols].split, &[x, &self.planes]);
        e.dispatch_thread_groups(size(cols / 64, batch), size(32, 1));
    }
    /// Full tiles of 32 positions, then one tile sized for the remainder. A
    /// position gets the same bits in either tile and next to any neighbours.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn project(
        &self,
        e: &ComputeCommandEncoderRef,
        w: &Buffer,
        shape: &Matrix,
        y: &Buffer,
        mode: u32,
        aux: &Buffer,
        batch: usize,
    ) {
        let k = &self.kernels[&shape.cols];
        let tail = batch % WIDE;
        let wide = batch / WIDE + usize::from(tail > NARROW);
        let narrow = usize::from((1..=NARROW).contains(&tail));
        for (kernel, first, tiles) in [(&k.wide, 0, wide), (&k.narrow, wide * WIDE, narrow)] {
            if tiles == 0 {
                continue;
            }
            bind(e, kernel, &[w, &self.planes, y, aux]);
            bytes(e, 4, &[shape.rows as u32, mode, first as u32, batch as u32]);
            e.dispatch_thread_groups(size(shape.rows / ROWS, tiles), size(128, 1));
        }
    }
    /// Attention for the positions of a page from `skip` on. The result equals
    /// the SIMD kernel up to rounding.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attend(
        &self,
        e: &ComputeCommandEncoderRef,
        [q, kv, out]: [&Buffer; 3],
        start: usize,
        layer: usize,
        skip: usize,
        batch: usize,
    ) {
        bind(e, &self.queries, &[q, &self.planes]);
        e.dispatch_thread_groups(size(self.heads, batch), size(32, 1));
        bind(e, &self.attention, &[&self.planes, kv, out]);
        bytes(
            e,
            3,
            &[start as u32, layer as u32, skip as u32, batch as u32],
        );
        e.dispatch_thread_groups(
            size(self.heads, (batch - skip).div_ceil(QUERIES)),
            size(32, 1),
        );
    }
}
