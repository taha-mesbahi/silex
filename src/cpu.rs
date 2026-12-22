use crate::Output;
use crate::{
    Backend,
    model::{Config, Mlp, Model},
    weights::{Matrix, pair},
};
use anyhow::Result;
use rayon::prelude::*;

pub trait Projection: Send {
    fn project(&self, id: usize, x: &[f32]) -> Result<Vec<f32>>;
}
pub struct Cpu {
    kv: Vec<u8>,
    projection: Option<Box<dyn Projection>>,
    logits: Vec<f32>,
}
impl Cpu {
    pub fn new(kv: usize, projection: Option<Box<dyn Projection>>) -> Self {
        Self {
            kv: vec![0; kv],
            projection,
            logits: vec![],
        }
    }
}

fn dot<const B: usize>(w: &[u32], x: &[f32]) -> f32 {
    let mut acc = [0.; 8];
    for (group, x) in w.chunks_exact(1 + 2 * B).zip(x.as_chunks::<64>().0.iter()) {
        let (s, b) = pair(group[0]);
        for (i, &word) in group[1..].iter().enumerate() {
            for j in 0..32 / B {
                let v = ((word >> (j * B)) & ((1 << B) - 1)) as f32;
                acc[j] += x[i * (32 / B) + j] * (v * s + b);
            }
        }
    }
    acc.iter().sum()
}
fn mul(m: &Matrix, x: &[f32]) -> Vec<f32> {
    let f = |i| {
        if m.bits == 4 {
            dot::<4>(m.row(i), x)
        } else {
            dot::<8>(m.row(i), x)
        }
    };
    if m.rows * m.cols < 1_000_000 {
        (0..m.rows).map(f).collect()
    } else {
        (0..m.rows)
            .into_par_iter()
            .with_min_len(128)
            .map(f)
            .collect()
    }
}
fn add(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
fn rms(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let scale = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + eps)
        .sqrt()
        .recip();
    x.iter().zip(w).map(|(a, b)| a * scale * b).collect()
}
pub fn ffn([gate, up, down]: [&Matrix; 3], x: &[f32]) -> Vec<f32> {
    let mut g = mul(gate, x);
    silu(&mut g, mul(up, x));
    mul(down, &g)
}
fn silu(g: &mut [f32], up: Vec<f32>) {
    for (z, u) in g.iter_mut().zip(up) {
        *z = *z / (1. + (-*z).exp()) * u;
    }
}
fn rope(x: &mut [f32], pos: usize, c: &Config, norm: Option<&[f32]>) {
    let half = c.dim() / 2;
    for head in x.chunks_exact_mut(c.dim()) {
        if let Some(w) = norm {
            head.copy_from_slice(&rms(head, w, c.eps));
        }
        for i in 0..half {
            let angle = pos as f32 * c.rope_theta.powf(-(i as f32) / half as f32);
            let (s, co) = angle.sin_cos();
            (head[i], head[i + half]) = (
                head[i] * co - head[i + half] * s,
                head[i] * s + head[i + half] * co,
            );
        }
    }
}
fn store(dst: &mut [u8], x: &[f32]) {
    let scale = x.iter().map(|v| v.abs()).fold(1e-12, f32::max) / 127.;
    dst[..4].copy_from_slice(&scale.to_le_bytes());
    for (v, o) in x.iter().zip(&mut dst[4..]) {
        *o = (v / scale).round().clamp(-127., 127.) as i8 as u8;
    }
}
fn scale(cache: &[u8]) -> f32 {
    f32::from_le_bytes(cache[..4].try_into().unwrap())
}
fn attention(c: &Config, kv: &[u8], q: &[f32], layer: usize, pos: usize) -> Vec<f32> {
    let mut out = vec![0.; c.q()];
    let d = c.dim();
    for (h, (query, answer)) in q.chunks_exact(d).zip(out.chunks_exact_mut(d)).enumerate() {
        let offset = (layer * 2 * c.kv + h / (c.heads / c.kv)) * (d + 4);
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.;
        for t in 0..=pos {
            let k = &kv[t * c.kv_stride() + offset..];
            let v = &k[c.kv * (d + 4)..];
            let score = query
                .iter()
                .zip(&k[4..])
                .map(|(x, &b)| x * b as i8 as f32)
                .sum::<f32>()
                * scale(k)
                / (d as f32).sqrt();
            let next = max.max(score);
            let prior = (max - next).exp();
            let weight = (score - next).exp();
            sum = sum * prior + weight;
            max = next;
            let vs = scale(v) * weight;
            for (dst, &b) in answer.iter_mut().zip(&v[4..]) {
                *dst = *dst * prior + b as i8 as f32 * vs;
            }
        }
        for v in answer {
            *v /= sum;
        }
    }
    out
}
impl Backend for Cpu {
    fn kv(&mut self) -> &mut [u8] {
        &mut self.kv
    }
    fn logits(&self, _: usize) -> &[f32] {
        &self.logits
    }
    fn forward(
        &mut self,
        m: &Model,
        ids: &[u32],
        start: usize,
        output: Output,
    ) -> Result<Vec<u32>> {
        let c = &m.c;
        let project = |id: usize, x: &[f32]| match &self.projection {
            Some(gpu) => gpu.project(id, x),
            None => Ok(mul(&m.matrices[id], x)),
        };
        let mut predictions = vec![];
        for (t, &id) in ids.iter().enumerate() {
            let pos = start + t;
            let mut x = m.matrices[m.embed].unpack(id as usize);
            for (l, layer) in m.layers.iter().enumerate() {
                let n = rms(&x, &m.vectors[layer.norm], c.eps);
                let [q, k, v] = layer.qkv;
                let mut qkv = [project(q, &n)?, project(k, &n)?, project(v, &n)?];
                if let Some(b) = layer.biases {
                    for (y, i) in qkv.iter_mut().zip(b) {
                        add(y, &m.vectors[i]);
                    }
                }
                let [mut q, mut k, v] = qkv;
                rope(
                    &mut q,
                    pos,
                    c,
                    layer.qk_norm.map(|a| m.vectors[a[0]].as_slice()),
                );
                rope(
                    &mut k,
                    pos,
                    c,
                    layer.qk_norm.map(|a| m.vectors[a[1]].as_slice()),
                );
                for (i, head) in k.chunks(c.dim()).chain(v.chunks(c.dim())).enumerate() {
                    let offset = pos * c.kv_stride() + (l * 2 * c.kv + i) * (c.dim() + 4);
                    store(&mut self.kv[offset..], head);
                }
                let a = attention(c, &self.kv, &q, l, pos);
                add(&mut x, &project(layer.o, &a)?);
                let n = rms(&x, &m.vectors[layer.post], c.eps);
                let y = match &layer.mlp {
                    Mlp::Dense([gate, up, down]) => {
                        let mut g = project(*gate, &n)?;
                        silu(&mut g, project(*up, &n)?);
                        project(*down, &g)?
                    }
                    Mlp::Sparse(experts) => {
                        let next = m.layers.get(l + 1).and_then(|next| match &next.mlp {
                            Mlp::Sparse(e) => Some(e),
                            _ => None,
                        });
                        experts.forward(&n, next)
                    }
                };
                add(&mut x, &y);
            }
            if output == Output::All || (output == Output::Last && t + 1 == ids.len()) {
                let n = rms(&x, &m.vectors[m.norm], c.eps);
                self.logits = project(m.output, &n)?;
                predictions.push(crate::argmax(&self.logits)?);
            }
        }
        Ok(predictions)
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn kv_sign_and_scale() {
        let mut storage = [0; 8];
        super::store(&mut storage, &[-1., 0., 1., 0.4]);
        assert_eq!(storage[4] as i8, -127);
        assert_eq!(storage[6], 127);
        assert!((super::scale(&storage) * storage[7] as f32 - 0.4).abs() < 0.004);
    }
}
