//! Startup checks for the prompt kernels. They depend on how a GPU lays out
//! matrix elements. A GPU that differs would give plausible but wrong numbers,
//! so small random products are compared before any real use.
use super::neural::{self, FAR, KV_PADDING, NARROW, Neural, WIDE};
use super::*;
use crate::model::Config;

pub(super) struct SelfTest<'a> {
    device: &'a DeviceRef,
    queue: &'a CommandQueueRef,
    batch: usize,
}
/// Rows of a test matrix. A virtual GPU passed with two groups of 32 rows and
/// failed with twelve, so the check keeps many groups busy at once.
const ROWS: usize = 512;
/// A random packed matrix of `ROWS` rows.
struct Sample {
    words: Vec<u32>,
    bits: usize,
    cols: usize,
}
/// Xorshift32 is enough to fill test tensors.
struct Noise(u32);
impl Noise {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// Uniform between -0.5 and 0.5.
    fn signed(&mut self) -> f32 {
        self.next() as f32 / u32::MAX as f32 - 0.5
    }
}
impl Sample {
    fn new(noise: &mut Noise, bits: usize, cols: usize) -> Self {
        let mut words: Vec<u32> = (0..ROWS * cols * bits / 32).map(|_| noise.next()).collect();
        let middle = ((1 << bits) as f32 / 2.) - 0.7;
        for _ in 0..ROWS * cols / 64 {
            let size = (noise.next() % 1000 + 200) as f32 * 1e-5;
            let scale = if noise.next().is_multiple_of(2) {
                size
            } else {
                -size
            };
            let [s, b] =
                [scale, -middle * scale].map(|v| u32::from(half::f16::from_f32(v).to_bits()));
            words.push(s | (b << 16));
        }
        Self { words, bits, cols }
    }
    /// Compare a few positions of `x` times this matrix with FP64.
    fn check(&self, x: &[f32], got: &[f32]) -> Result<()> {
        let Self { words, bits, cols } = self;
        let per_word = 32 / bits;
        let affine = &words[ROWS * cols / per_word..];
        let positions = got.len() / ROWS;
        (0..ROWS).into_par_iter().try_for_each(|row| {
            for pos in [0, 13, positions - 1] {
                let (mut sum, mut norm) = (0f64, 0f64);
                for (i, &v) in x[pos * cols..][..*cols].iter().enumerate() {
                    let (s, b) = crate::weights::pair(affine[row * (cols / 64) + i / 64]);
                    let word = words[row * (cols / per_word) + i / per_word];
                    let code = (word >> (bits * (i % per_word))) & ((1 << bits) - 1);
                    let term = f64::from(v) * (f64::from(s) * f64::from(code) + f64::from(b));
                    sum += term;
                    norm += term * term;
                }
                let got = f64::from(got[pos * ROWS + row]);
                // A NaN must fail too.
                ensure!(
                    (sum - got).abs() <= 1e-5 * norm.sqrt(),
                    "self-test mismatch for Q{bits} width {cols}: {got} instead of {sum}"
                );
            }
            Ok(())
        })
    }
}
impl<'a> SelfTest<'a> {
    pub fn new(device: &'a DeviceRef, queue: &'a CommandQueueRef, batch: usize) -> Self {
        Self {
            device,
            queue,
            batch,
        }
    }
    fn upload<T: bytemuck::NoUninit>(&self, data: &[T]) -> Buffer {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        self.device
            .new_buffer_with_data(bytes.as_ptr().cast(), bytes.len() as u64, STORAGE)
    }
    fn run(
        &self,
        count: usize,
        encode: impl Fn(&ComputeCommandEncoderRef, &Buffer),
    ) -> Result<Vec<f32>> {
        let out = self.device.new_buffer((count * 4) as u64, STORAGE);
        let cmd = self.queue.new_command_buffer();
        let e = cmd.new_compute_command_encoder();
        encode(e, &out);
        e.end_encoding();
        cmd.commit();
        cmd.wait_until_completed();
        ensure!(
            cmd.status() == MTLCommandBufferStatus::Completed,
            "self-test did not complete"
        );
        // The command has finished and the slice is copied before `out` is freed.
        Ok(unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), count) }.to_vec())
    }
    /// Magnitudes from 1e-3 to 1e5, beyond the range of a plain FP16 value.
    fn activations(&self, noise: &mut Noise, cols: usize) -> Vec<f32> {
        (0..self.batch * cols)
            .map(|i| noise.signed() * 10f32.powi((i / 64 % 9) as i32 - 3))
            .collect()
    }
    /// Compare with FP64 on the CPU, and both tile sizes with each other.
    pub fn projection(&self, neural: &Neural, cols: usize) -> Result<()> {
        let batch = self.batch;
        let mut noise = Noise(0x9e37_79b9);
        let sample = Sample::new(&mut noise, 4, cols);
        let x = self.activations(&mut noise, cols);
        let (weights, input) = (self.upload(&sample.words), self.upload(&x));
        let kernels = &neural.kernels[&cols];
        let product = |kernel: &Pipeline, tile: usize| {
            self.run(batch * ROWS, |e, y| {
                neural.split(e, &input, cols, batch);
                bind(e, kernel, &[&weights, &neural.planes, y, &input]);
                bytes(e, 4, &[ROWS as u32, 0, 0, batch as u32]);
                e.dispatch_thread_groups(size(ROWS / neural::ROWS, batch / tile), size(128, 1));
            })
        };
        let wide = product(&kernels.wide, WIDE)?;
        let narrow = product(&kernels.narrow, NARROW)?;
        ensure!(
            wide.iter()
                .zip(narrow)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "self-test tiles disagree for width {cols}"
        );
        sample.check(&x, &wide)
    }
    /// Compare the 8 by 8 SIMD tiles with FP64. Each kernel fills one page.
    pub fn tiles(&self, bits: usize, cols: usize, kernels: [(&Pipeline, usize); 2]) -> Result<()> {
        let mut noise = Noise(0x6a09_e667);
        let sample = Sample::new(&mut noise, bits, cols);
        let x = self.activations(&mut noise, cols);
        let (weights, input) = (self.upload(&sample.words), self.upload(&x));
        for (kernel, page) in kernels {
            if page > self.batch {
                continue;
            }
            let got = self.run(page * ROWS, |e, y| {
                bind(e, kernel, &[&weights, &input, y, &input]);
                bytes(e, 4, &[ROWS as u32, 0, 0, page as u32]);
                e.dispatch_thread_groups(size(ROWS / 32, 1), size(128, 1));
            })?;
            sample.check(&x, &got)?;
        }
        Ok(())
    }
    /// Compare with the FP32 SIMD kernel across a chunk boundary.
    pub fn attention(&self, neural: &Neural, c: &Config, simd: &Pipeline) -> Result<()> {
        let batch = self.batch;
        let mut noise = Noise(0x2545_f491);
        let (stride, slot) = (c.kv_stride(), c.dim() + 4);
        let mut kv = vec![0u8; (FAR + batch + KV_PADDING) * stride];
        for position in kv.chunks_mut(stride) {
            for head in position[..2 * c.kv * slot].chunks_mut(slot) {
                let scale = (noise.signed() + 1.) * 0.02;
                head[..4].copy_from_slice(&scale.to_ne_bytes());
                head[4..].fill_with(|| (noise.next() % 255) as u8);
                // The cache never stores -128.
                head[4..]
                    .iter_mut()
                    .filter(|v| **v == 128)
                    .for_each(|v| *v = 0);
            }
        }
        let q: Vec<f32> = (0..batch * c.q()).map(|_| noise.signed()).collect();
        let (kv, q) = (self.upload(&kv), self.upload(&q));
        let want = self.run(batch * c.q(), |e, out| {
            bind(e, simd, &[&q, &kv, out]);
            bytes(e, 3, &[FAR as u32, 0, 0, 0]);
            e.dispatch_thread_groups(size(c.heads, batch), size(256, 1));
        })?;
        let got = self.run(batch * c.q(), |e, out| {
            neural.attend(e, [&q, &kv, out], FAR, 0, 0, batch);
        })?;
        for (a, b) in want.chunks(c.dim()).zip(got.chunks(c.dim())) {
            let norm = a.iter().map(|v| v * v).sum::<f32>().sqrt();
            let error = a
                .iter()
                .zip(b)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                .sqrt();
            ensure!(
                error <= 2e-5 * norm,
                "self-test attention mismatch: {}",
                error / norm
            );
        }
        Ok(())
    }
}
