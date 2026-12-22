//! Startup checks for the neural kernels. The element layout of a cooperative
//! tensor belongs to the driver. An unexpected layout would give plausible but
//! wrong numbers, so small random products are compared before any real use.
use super::neural::{FAR, KV_PADDING, NARROW, Neural, ROWS, WIDE};
use super::*;
use crate::model::Config;

pub(super) struct SelfTest<'a> {
    device: &'a DeviceRef,
    queue: &'a CommandQueueRef,
    neural: &'a Neural,
    batch: usize,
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
impl<'a> SelfTest<'a> {
    pub fn new(
        device: &'a DeviceRef,
        queue: &'a CommandQueueRef,
        neural: &'a Neural,
        batch: usize,
    ) -> Self {
        Self {
            device,
            queue,
            neural,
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
    /// Compare with FP64 on the CPU, and both tile sizes with each other.
    pub fn projection(&self, cols: usize) -> Result<()> {
        let Self { neural, batch, .. } = *self;
        let mut noise = Noise(0x9e37_79b9);
        let mut words: Vec<u32> = (0..ROWS * cols / 8).map(|_| noise.next()).collect();
        for _ in 0..ROWS * cols / 64 {
            let size = (noise.next() % 1000 + 200) as f32 * 1e-5;
            let scale = if noise.next().is_multiple_of(2) {
                size
            } else {
                -size
            };
            let [s, b] = [scale, -7.3 * scale].map(|v| u32::from(half::f16::from_f32(v).to_bits()));
            words.push(s | (b << 16));
        }
        // Magnitudes from 1e-3 to 1e5, beyond the range of a plain FP16 value.
        let x: Vec<f32> = (0..batch * cols)
            .map(|i| noise.signed() * 10f32.powi((i / 64 % 9) as i32 - 3))
            .collect();
        let (weights, input) = (self.upload(&words), self.upload(&x));
        let kernels = &neural.kernels[&cols];
        let product = |kernel: &Pipeline, tile: usize| {
            self.run(batch * ROWS, |e, y| {
                neural.split(e, &input, cols, batch);
                bind(e, kernel, &[&weights, &neural.planes, y, &input]);
                bytes(e, 4, &[ROWS as u32, 0, 0, batch as u32]);
                e.dispatch_thread_groups(size(1, batch / tile), size(128, 1));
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
        for pos in [0, 13, batch - 1] {
            for row in 0..ROWS {
                let mut sum = 0f64;
                let mut norm = 0f64;
                for (i, &v) in x[pos * cols..][..cols].iter().enumerate() {
                    let affine = words[ROWS * cols / 8 + row * (cols / 64) + i / 64];
                    let (s, b) = crate::weights::pair(affine);
                    let code = (words[row * (cols / 8) + i / 8] >> (4 * (i % 8))) & 15;
                    let term = f64::from(v) * (f64::from(s) * f64::from(code) + f64::from(b));
                    sum += term;
                    norm += term * term;
                }
                let got = f64::from(wide[pos * ROWS + row]);
                ensure!(
                    (sum - got).abs() <= 1e-5 * norm.sqrt(),
                    "self-test mismatch for width {cols}: {got} instead of {sum}"
                );
            }
        }
        Ok(())
    }
    /// Compare with the FP32 SIMD kernel across a chunk boundary.
    pub fn attention(&self, c: &Config, simd: &Pipeline) -> Result<()> {
        let Self { neural, batch, .. } = *self;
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
