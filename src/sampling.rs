//! Optional random token selection. Requests without a temperature keep the
//! exact greedy path and never reach this module.
use anyhow::{Result, ensure};

#[derive(Clone, Debug)]
pub struct Sampling {
    temperature: f32,
    top_p: f32,
    state: u64,
}
impl Sampling {
    /// Returns `None` for greedy requests. The same seed repeats a reply.
    pub fn new(temperature: f32, top_p: f32, seed: Option<u64>) -> Result<Option<Self>> {
        ensure!(
            (0. ..=2.).contains(&temperature),
            "temperature must be between 0 and 2"
        );
        ensure!(
            top_p > 0. && top_p <= 1.,
            "top_p must be above 0 and at most 1"
        );
        // A tiny temperature would overflow the scaled logits.
        Ok((temperature >= 0.01).then(|| Self {
            temperature,
            top_p,
            state: seed.unwrap_or_else(entropy),
        }))
    }
    // SplitMix64. Sampling needs speed and repeatability, not secrecy.
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn pick(&mut self, logits: &[f32]) -> Result<u32> {
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        ensure!(
            peak.is_finite() && logits.iter().all(|v| v.is_finite()),
            "non-finite logit"
        );
        let mut weights: Vec<(f32, u32)> = logits
            .iter()
            .zip(0..)
            .map(|(&z, id)| (((z - peak) / self.temperature).exp(), id))
            .collect();
        let total: f64 = weights.iter().map(|w| f64::from(w.0)).sum();
        let mut mass = total;
        if self.top_p < 1. {
            mass = nucleus(&mut weights, f64::from(self.top_p) * total);
        }
        let mut left = self.uniform() * mass;
        for &(weight, id) in &weights {
            left -= f64::from(weight);
            if left < 0. {
                return Ok(id);
            }
        }
        // Rounding can leave a tiny remainder after the last candidate.
        Ok(weights
            .iter()
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(0, |w| w.1))
    }
}

/// Keep the fewest most likely tokens whose weight reaches `target`. Sorting a
/// growing head avoids sorting the full vocabulary for each token.
fn nucleus(weights: &mut Vec<(f32, u32)>, target: f64) -> f64 {
    let order = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
    let mut head = 64;
    loop {
        let all = head >= weights.len();
        if !all {
            weights.select_nth_unstable_by(head, order);
        }
        let end = head.min(weights.len());
        weights[..end].sort_unstable_by(order);
        let mut mass = 0.;
        for i in 0..end {
            mass += f64::from(weights[i].0);
            if mass >= target {
                weights.truncate(i + 1);
                return mass;
            }
        }
        if all {
            return mass;
        }
        head *= 8;
    }
}

fn entropy() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    // The standard library seeds each hasher from the operating system.
    std::collections::hash_map::RandomState::new()
        .build_hasher()
        .finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequencies_follow_the_softmax() -> Result<()> {
        let logits = [2f32, 1., 0., -1.];
        let mut s = Sampling::new(1., 1., Some(3))?.unwrap();
        let mut counts = [0f64; 4];
        for _ in 0..40_000 {
            counts[s.pick(&logits)? as usize] += 1. / 40_000.;
        }
        let total: f64 = logits.iter().map(|&z| f64::from(z).exp()).sum();
        for (count, z) in counts.iter().zip(logits) {
            assert!((count - f64::from(z).exp() / total).abs() < 0.01);
        }
        Ok(())
    }
    #[test]
    fn nucleus_keeps_the_smallest_sufficient_set() -> Result<()> {
        // Softmax weights are close to 0.64, 0.24, 0.09 and 0.03.
        let mut s = Sampling::new(1., 0.7, Some(1))?.unwrap();
        for _ in 0..2_000 {
            assert!(s.pick(&[0., 2., 1., -1.])? != 3);
            assert!(s.pick(&[2., 1., 0., -1.])? < 2);
        }
        // A flat vocabulary forces the head to grow past its first size.
        let mut flat: Vec<_> = (0..5_000).map(|id| (1f32, id)).collect();
        assert_eq!(nucleus(&mut flat, 2_500.), 2_500.);
        assert_eq!(flat.len(), 2_500);
        Ok(())
    }
    #[test]
    fn seeds_repeat_and_bounds_are_checked() -> Result<()> {
        let logits: Vec<f32> = (0..100).map(|i| (i % 7) as f32).collect();
        let draw = |seed| -> Result<Vec<u32>> {
            let mut s = Sampling::new(0.8, 0.9, Some(seed))?.unwrap();
            (0..20).map(|_| s.pick(&logits)).collect()
        };
        assert_eq!(draw(5)?, draw(5)?);
        assert_ne!(draw(5)?, draw(6)?);
        assert!(Sampling::new(0., 1., None)?.is_none());
        for (t, p) in [(-1., 1.), (2.1, 1.), (f32::NAN, 1.), (1., 0.), (1., 1.1)] {
            assert!(Sampling::new(t, p, None).is_err());
        }
        assert!(
            Sampling::new(1., 1., None)?
                .unwrap()
                .pick(&[f32::NAN, 1.])
                .is_err()
        );
        Ok(())
    }
}
