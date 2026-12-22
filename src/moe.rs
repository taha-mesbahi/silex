//! CPU Qwen3-MoE. A speculative prefetch can affect residency, never routing.
use crate::{
    cpu::ffn,
    model::Config,
    weights::{Matrix, Precision, Source},
};
use rayon::prelude::*;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, OnceLock},
};

type Packed = [Matrix; 3];
type Slot = Arc<OnceLock<Packed>>;
pub struct Experts {
    pub(crate) router: Vec<f32>,
    pub(crate) sources: Vec<[Source; 3]>,
    k: usize,
    renorm: bool,
    pub(crate) bits: usize,
    hot: Mutex<VecDeque<(usize, Slot)>>,
}
impl Experts {
    pub fn new(router: Vec<f32>, sources: Vec<[Source; 3]>, c: &Config, p: Precision) -> Self {
        Self {
            router,
            sources,
            k: c.num_experts_per_tok,
            renorm: c.norm_topk_prob,
            bits: if p == Precision::Q8 { 8 } else { 4 },
            hot: Mutex::new(VecDeque::new()),
        }
    }
    fn fetch(&self, id: usize) -> Slot {
        let slot = {
            let mut lru = self.hot.lock().unwrap();
            let slot = lru
                .iter()
                .position(|(i, _)| *i == id)
                .map(|i| lru.remove(i).unwrap().1)
                .unwrap_or_default();
            lru.push_front((id, slot.clone()));
            lru.truncate(2 * self.k);
            slot
        };
        slot.get_or_init(|| self.sources[id].each_ref().map(|s| s.pack(self.bits)));
        slot
    }
    pub fn forward(&self, x: &[f32], next: Option<&Arc<Self>>) -> Vec<f32> {
        let mut ranks = self
            .router
            .chunks_exact(x.len())
            .enumerate()
            .map(|(i, row)| (i, row.iter().zip(x).map(|(a, b)| a * b).sum::<f32>()))
            .collect::<Vec<_>>();
        ranks.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max = ranks[0].1;
        let sum = ranks
            .iter()
            .take(if self.renorm { self.k } else { ranks.len() })
            .map(|e| (e.1 - max).exp())
            .sum::<f32>();
        ranks.truncate(self.k);
        if let Some(next) = next {
            let predicted = ranks[0].0;
            let bank = Arc::clone(next);
            rayon::spawn(move || {
                bank.fetch(predicted);
            });
        }
        // Collect in routing order for deterministic floating-point reduction.
        let parts = ranks
            .par_iter()
            .map(|&(i, logit)| {
                let slot = self.fetch(i);
                let weights = slot.get().unwrap();
                (ffn(weights.each_ref(), x), (logit - max).exp() / sum)
            })
            .collect::<Vec<_>>();
        let mut y = vec![0.; x.len()];
        for (out, weight) in parts {
            for (dst, v) in y.iter_mut().zip(out) {
                *dst += v * weight;
            }
        }
        y
    }
}
