//! Common representation for freshly quantized and already packed MLX tensors.
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use memmap2::Mmap;
use rayon::prelude::*;
use safetensors::{Dtype, SafeTensors};
use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

pub const GROUP: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, clap::ValueEnum)]
pub enum Precision {
    Mixed,
    Q4,
    Q8,
}

#[derive(Clone)]
pub struct Tensor {
    file: Arc<Mmap>,
    #[cfg(target_os = "macos")]
    shard: Arc<File>,
    offset: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}
impl Tensor {
    #[inline]
    fn read(&self, i: usize) -> f32 {
        let start = self.offset;
        let short = || u16::from_le_bytes(self.file[start + 2 * i..][..2].try_into().unwrap());
        match self.dtype {
            Dtype::F16 => f16::from_bits(short()).to_f32(),
            Dtype::BF16 => bf16::from_bits(short()).to_f32(),
            Dtype::F32 => f32::from_bits(self.word(i)),
            _ => unreachable!(),
        }
    }
    fn word(&self, i: usize) -> u32 {
        u32::from_le_bytes(self.file[self.offset + 4 * i..][..4].try_into().unwrap())
    }
    fn check(&self, shape: &[usize]) -> Result<()> {
        ensure!(
            self.shape == shape && matches!(self.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32),
            "expected float {shape:?}, found {:?} {:?}",
            self.dtype,
            self.shape
        );
        Ok(())
    }
}
pub struct Archive(pub HashMap<String, Tensor>);
impl Archive {
    pub fn open(dir: &Path, mut hash: Option<&mut blake3::Hasher>) -> Result<Self> {
        let mut files = std::fs::read_dir(dir)?
            .map(|e| Ok(e?.path()))
            .collect::<Result<Vec<_>>>()?;
        files.retain(|p| p.extension().is_some_and(|s| s == "safetensors"));
        files.sort();
        ensure!(!files.is_empty(), "no .safetensors in {}", dir.display());
        let mut all = HashMap::new();
        for path in files {
            // The caller must keep checkpoint files immutable while mapped.
            let mut shard = File::open(&path)?;
            let file = Arc::new(unsafe { Mmap::map(&shard)? });
            if let Some(h) = &mut hash {
                // Keep fingerprinting bounded even for a 5 GB shard.
                h.update_reader(&mut shard)?;
            }
            #[cfg(target_os = "macos")]
            let shard = Arc::new(shard);
            let (len, meta) = SafeTensors::read_metadata(&file)?;
            for (name, info) in meta.tensors() {
                let t = Tensor {
                    file: file.clone(),
                    #[cfg(target_os = "macos")]
                    shard: shard.clone(),
                    offset: 8 + len + info.data_offsets.0,
                    shape: info.shape.clone(),
                    dtype: info.dtype,
                };
                ensure!(
                    all.insert(name.clone(), t).is_none(),
                    "duplicate tensor {name}"
                );
            }
        }
        Ok(Self(all))
    }
    fn get(&self, key: &str) -> Result<Tensor> {
        self.0
            .get(key)
            .cloned()
            .with_context(|| format!("missing tensor {key}"))
    }
    pub fn floats(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let t = self.get(key)?;
        t.check(shape).with_context(|| key.to_owned())?;
        let values = (0..shape.iter().product())
            .map(|i| t.read(i))
            .collect::<Vec<_>>();
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite {key}");
        Ok(values)
    }
    pub fn expert(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        index: usize,
        count: usize,
    ) -> Result<Source> {
        self.projection(name, rows, cols, Some((index, count)))
    }
    pub fn source(&self, name: &str, rows: usize, cols: usize) -> Result<Source> {
        self.projection(name, rows, cols, None)
    }
    fn projection(
        &self,
        name: &str,
        rows: usize,
        cols: usize,
        expert: Option<(usize, usize)>,
    ) -> Result<Source> {
        let tensor = |suffix: &str| -> Result<Tensor> {
            let mut t = self.get(&format!("{name}.{suffix}"))?;
            if let Some((index, count)) = expert {
                ensure!(
                    t.shape.len() == 3 && t.shape[0] == count && index < count,
                    "invalid expert axis in {name}"
                );
                t.shape.remove(0);
                ensure!(
                    t.dtype.bitsize().is_multiple_of(8),
                    "unaligned expert element"
                );
                let bytes = t.shape.iter().product::<usize>() * (t.dtype.bitsize() / 8);
                t.offset += index * bytes;
            }
            Ok(t)
        };
        ensure!(
            cols.is_multiple_of(GROUP),
            "{name}: width must be a multiple of 64"
        );
        let w = tensor("weight")?;
        let mut affine = None;
        if w.dtype == Dtype::U32 {
            let scales = tensor("scales")?;
            let biases = tensor("biases")?;
            scales.check(&[rows, cols / GROUP])?;
            biases.check(&[rows, cols / GROUP])?;
            let bits = match w.shape.as_slice() {
                [r, c] if *r == rows && *c == cols / 8 => 4,
                [r, c] if *r == rows && *c == cols / 4 => 8,
                _ => bail!("unsupported packed shape for {name}"),
            };
            affine = Some((scales, biases, bits));
        } else {
            w.check(&[rows, cols]).with_context(|| name.to_owned())?;
        }
        Ok(Source {
            w,
            affine,
            rows,
            cols,
        })
    }
}
pub struct Source {
    w: Tensor,
    affine: Option<(Tensor, Tensor, usize)>,
    rows: usize,
    cols: usize,
}
#[derive(Clone)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub bits: usize,
    pub words: Vec<u32>,
}
#[inline]
fn pack_pair(s: f32, b: f32) -> u32 {
    u32::from(f16::from_f32(s).to_bits()) | (u32::from(f16::from_f32(b).to_bits()) << 16)
}
#[inline]
pub fn pair(p: u32) -> (f32, f32) {
    (
        f16::from_bits(p as u16).to_f32(),
        f16::from_bits((p >> 16) as u16).to_f32(),
    )
}
fn encode(group: &[f32; GROUP], bits: usize, out: &mut [u32]) -> f32 {
    let min = group.iter().copied().fold(f32::INFINITY, f32::min);
    let max = group.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let levels = ((1 << bits) - 1) as f32;
    out.fill(0);
    out[0] = pack_pair((max - min) / levels, min);
    let (scale, bias) = pair(out[0]);
    let inv = if scale == 0. { 0. } else { 1. / scale };
    let mut err = 0.;
    for (i, &v) in group.iter().enumerate() {
        let q = ((v - bias) * inv).round().clamp(0., levels) as u32;
        out[1 + i * bits / 32] |= q << ((i * bits) % 32);
        err += (v - (scale * q as f32 + bias)).powi(2);
    }
    err
}
impl Source {
    fn group(&self, g: usize) -> [f32; GROUP] {
        std::array::from_fn(|i| self.w.read(g * GROUP + i))
    }
    pub fn native(&self) -> Option<usize> {
        self.affine.as_ref().map(|t| t.2)
    }
    // Deterministic stratified sample. This estimates weight error, not task accuracy.
    pub fn relative_error(&self) -> f32 {
        let n = self.rows * self.cols / GROUP;
        let mut signal = 0.;
        let mut noise = 0.;
        for i in 0..n.min(512) {
            let x = self.group(i * n / n.min(512));
            signal += x.iter().map(|v| v * v).sum::<f32>();
            noise += encode(&x, 4, &mut [0; 9]);
        }
        noise / signal.max(1e-20)
    }
    pub fn layout(&self, bits: usize) -> Matrix {
        Matrix {
            rows: self.rows,
            cols: self.cols,
            bits: self.native().unwrap_or(bits),
            words: vec![],
        }
    }
    #[cfg(target_os = "macos")]
    pub fn prefetch(&self) {
        use std::os::fd::AsRawFd;
        if let Some((_, _, bits)) = &self.affine
            && let Ok(count) = i32::try_from(self.rows * self.cols * bits / 8)
        {
            let hint = libc::radvisory {
                ra_offset: self.w.offset as i64,
                ra_count: count,
            };
            // Darwin reads ahead asynchronously into its file cache. The
            // descriptor is live and fcntl copies the advisory during the call.
            // Failure only loses a hint. read_exact_at checks the actual I/O.
            unsafe {
                libc::fcntl(self.w.shard.as_raw_fd(), libc::F_RDADVISE, &hint);
            }
        }
    }
    // Metal consumes contiguous codes followed by all scale/offset pairs.
    // Copy directly from the shard, without the intermediate CPU row layout.
    #[cfg(target_os = "macos")]
    pub fn write_split(&self, bits: usize, out: &mut [u32]) -> Result<()> {
        let groups = self.rows * self.cols / GROUP;
        let (codes, params) = out.split_at_mut(groups * 2 * bits);
        assert_eq!(groups, params.len());
        if let Some((s, b, native)) = &self.affine {
            assert_eq!(bits, *native);
            // Positional reads go straight into shared Metal storage. The
            // large code tensor never becomes a second process mapping.
            use std::os::unix::fs::FileExt;
            self.w
                .shard
                .read_exact_at(bytemuck::cast_slice_mut(codes), self.w.offset as u64)?;
            params
                .par_iter_mut()
                .with_min_len(16384)
                .enumerate()
                .for_each(|(i, param)| *param = pack_pair(s.read(i), b.read(i)));
        } else {
            params
                .par_iter_mut()
                .zip(codes.par_chunks_exact_mut(2 * bits))
                .with_min_len(512)
                .enumerate()
                .for_each(|(i, (param, packed))| {
                    let mut group = [0; 17];
                    encode(&self.group(i), bits, &mut group);
                    *param = group[0];
                    packed.copy_from_slice(&group[1..=2 * bits]);
                });
        }
        Ok(())
    }
    pub fn pack(&self, bits: usize) -> Matrix {
        let bits = self.native().unwrap_or(bits);
        let stride = 2 * bits + 1;
        let mut words = vec![0; self.rows * self.cols / GROUP * stride];
        words
            .par_chunks_exact_mut(stride)
            .with_min_len(512)
            .enumerate()
            .for_each(|(g, o)| {
                if let Some((s, b, _)) = &self.affine {
                    o[0] = pack_pair(s.read(g), b.read(g));
                    for (i, x) in o[1..].iter_mut().enumerate() {
                        *x = self.w.word(g * 2 * bits + i);
                    }
                } else {
                    encode(&self.group(g), bits, o);
                }
            });
        Matrix {
            rows: self.rows,
            cols: self.cols,
            bits,
            words,
        }
    }
}
impl Matrix {
    pub fn bytes(&self) -> usize {
        self.rows * self.cols / GROUP * (2 * self.bits + 1) * 4
    }
    pub fn row(&self, i: usize) -> &[u32] {
        let stride = self.cols / GROUP * (2 * self.bits + 1);
        &self.words[i * stride..][..stride]
    }
    pub fn unpack(&self, i: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.cols);
        for block in self.row(i).chunks_exact(2 * self.bits + 1) {
            let (s, b) = pair(block[0]);
            for &word in &block[1..] {
                for j in (0..32).step_by(self.bits) {
                    out.push(s * ((word >> j) & ((1 << self.bits) - 1)) as f32 + b);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packing_order_and_error() {
        for bits in [4, 8] {
            let mut m = Matrix {
                rows: 1,
                cols: 64,
                bits,
                words: vec![0; 2 * bits + 1],
            };
            let x = std::array::from_fn(|i| i as f32 / 32. - 1.);
            encode(&x, bits, &mut m.words);
            for (a, b) in x.iter().zip(m.unpack(0)) {
                assert!((a - b).abs() < 1.1 / ((1 << bits) - 1) as f32);
            }
            encode(&[-0.5; 64], bits, &mut m.words);
            assert_eq!(m.unpack(0), [-0.5; 64]);
        }
    }
}
