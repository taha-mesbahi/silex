use crate::Output;
use crate::{
    BATCH, Backend,
    cache::{Hits, Pages},
    chat::Stopper,
    cpu::Cpu,
    memory::Plan,
    model::Model,
    sampling::Sampling,
    weights::Precision,
};
use anyhow::{Result, anyhow, bail, ensure};
use serde::Serialize;
use std::{path::Path, time::Instant};
use tokenizers::Tokenizer;

#[derive(Clone, Copy, Debug, clap::ValueEnum, PartialEq)]
pub enum Device {
    Auto,
    Cpu,
    Metal,
    /// Keep the v0.2 order of floating-point operations on large Q4 models.
    MetalStrict,
    #[cfg(feature = "vulkan")]
    Vulkan,
    #[cfg(feature = "cuda")]
    Cuda,
}
impl Device {
    pub fn metal(self, m: &Model) -> bool {
        if matches!(self, Device::Metal | Device::MetalStrict) {
            return true;
        }
        #[cfg(target_os = "macos")]
        {
            self == Device::Auto
                && m.metal_experts_supported()
                && metal::Device::system_default().is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = m;
            false
        }
    }
}
pub struct Session {
    pub plan: Plan,
    pub m: Model,
    pub backend: Box<dyn Backend>,
    pub device: &'static str,
    pub context: usize,
}
impl Session {
    pub fn load(
        path: &Path,
        precision: Precision,
        device: Device,
        context: usize,
        budget: usize,
        ram: usize,
        persistent: bool,
    ) -> Result<Self> {
        let mut m = Model::prepare(path, precision, persistent)?;
        let plan = Plan::new(&m, context, budget, ram, device.metal(&m))?;
        plan.validate()?;
        let context = plan.context;
        let bytes = plan.kv_bytes;
        #[cfg(target_os = "macos")]
        if device.metal(&m) {
            let strict = device == Device::MetalStrict;
            let backend = Box::new(crate::apple::Apple::planned(&mut m, &plan, strict)?);
            // Old Metal cache pages may contain a different rounding history.
            let mut key = blake3::Hasher::new();
            key.update(b"metal-kv-0.5")
                .update(backend.prompt_kernel().as_bytes())
                .update(m.fingerprint.as_bytes());
            m.fingerprint = key.finalize();
            return Ok(Self {
                plan,
                m,
                backend,
                device: if strict { "metal-strict" } else { "metal" },
                context,
            });
        }
        ensure!(
            !matches!(device, Device::Metal | Device::MetalStrict),
            "Metal requires macOS"
        );
        m.pack_cpu();
        let (name, projection): (&'static str, Option<Box<dyn crate::cpu::Projection>>) =
            match device {
                #[cfg(feature = "vulkan")]
                Device::Vulkan => ("vulkan", Some(Box::new(crate::vulkan::Vulkan::new(&m)?))),
                #[cfg(feature = "cuda")]
                Device::Cuda => ("cuda", Some(Box::new(crate::cuda::Cuda::new(&m)?))),
                _ => ("cpu", None),
            };
        if projection.is_some() {
            for (id, matrix) in m.matrices.iter_mut().enumerate() {
                if id != m.embed {
                    matrix.words = Vec::new();
                }
            }
        }
        Ok(Self {
            plan,
            m,
            backend: Box::new(Cpu::new(bytes, projection)),
            device: name,
            context,
        })
    }
    fn eval(&mut self, ids: &[u32], pos: usize, output: Output) -> Result<Vec<u32>> {
        ensure!(ids.len() <= BATCH, "invalid batch");
        self.check(ids, pos)?;
        self.backend.forward(&self.m, ids, pos, output)
    }
    fn prefill(&mut self, ids: &[u32], pos: usize, live: &mut dyn FnMut() -> bool) -> Result<u32> {
        self.check(ids, pos)?;
        self.backend.prefill(&self.m, ids, pos, live)
    }
    /// Logits of the last evaluated position.
    fn logits(&self) -> &[f32] {
        self.backend.logits(self.m.c.vocab)
    }
    fn check(&self, ids: &[u32], pos: usize) -> Result<()> {
        ensure!(
            !ids.is_empty() && pos + ids.len() <= self.context,
            "invalid batch"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.m.c.vocab),
            "token outside vocabulary"
        );
        Ok(())
    }
}
#[derive(Default, Serialize, Clone, Debug)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cache: Hits,
    pub ttft_ms: f64,
    pub first_token_reused: bool,
    pub decode_tps: f64,
    pub total_ms: f64,
    pub proposed: usize,
    pub accepted: usize,
    pub decode_passes: usize,
    /// `length`, `stop` for an end token or `stop_sequence`.
    pub finish_reason: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stop_sequence: Option<String>,
}
/// Options of one request.
pub struct Ask {
    pub cap: usize,
    pub cache: bool,
    pub sampling: Option<Sampling>,
    pub stops: Stopper,
}
impl Ask {
    pub fn greedy(cap: usize, cache: bool) -> Self {
        Self {
            cap,
            cache,
            sampling: None,
            stops: Stopper::default(),
        }
    }
}
pub struct Run {
    pub text: String,
    pub stats: Stats,
    pub ids: Vec<u32>,
}
pub struct Engine {
    pub session: Session,
    pub draft: Option<Session>,
    pub pages: Pages,
    pub tokenizer: Tokenizer,
    pub name: String,
    pub stops: Vec<u32>,
    pub window: usize,
    pub last_prompt: Option<(blake3::Hash, u32)>,
    /// The model has a thinking switch. `think` is its default position.
    pub hybrid: bool,
    pub think: bool,
}
fn lookup(history: &[u32], k: usize) -> Vec<u32> {
    if k == 0 || history.len() < 3 {
        return vec![];
    }
    for n in (2..=history.len().saturating_sub(1).min(8)).rev() {
        let suffix = &history[history.len() - n..];
        if let Some(i) = history[..history.len() - 1]
            .windows(n)
            .rposition(|w| w == suffix)
        {
            return history[i + n..(i + n + k).min(history.len())].to_vec();
        }
    }
    vec![]
}
fn verified(guesses: &[u32], actual: &[u32]) -> usize {
    guesses
        .iter()
        .zip(actual)
        .take_while(|(a, b)| a == b)
        .count()
}
fn draft_tokens(d: &mut Session, h: &[u32], cursor: &mut usize, k: usize) -> Result<Vec<u32>> {
    // Refill only committed positions. Rejected slots are overwritten next round.
    let mut seq = h.to_vec();
    *cursor = (*cursor).min(h.len() - 1);
    while seq.len() < h.len() + k {
        let end = seq.len().min(*cursor + BATCH);
        let token = d.eval(&seq[*cursor..end], *cursor, Output::Last)?[0];
        *cursor = end;
        if end == seq.len() {
            seq.push(token);
        }
    }
    Ok(seq.split_off(h.len()))
}
impl Engine {
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode(text, false)
            .map_err(|e| anyhow!("{e}"))?
            .get_ids()
            .to_vec())
    }
    pub fn run(
        &mut self,
        prompt: &[u32],
        ask: Ask,
        mut emit: impl FnMut(&str, &Stats) -> bool,
    ) -> Result<Run> {
        let Ask {
            cap,
            cache: use_cache,
            mut sampling,
            mut stops,
        } = ask;
        ensure!(
            !prompt.is_empty()
                && cap > 0
                && cap <= self.session.context
                && prompt.len() <= self.session.context - cap,
            "prompt ({} tokens) + output ({cap}) exceeds context ({}) or is empty",
            prompt.len(),
            self.session.context
        );
        let now = Instant::now();
        // The last successful request leaves its complete prompt KV in
        // place. Invalidate before any new work, including cancelled runs.
        let key = (use_cache && self.session.plan.prefix_ram_bytes >= 32)
            .then(|| blake3::hash(bytemuck::cast_slice(prompt)));
        // Only the greedy winner is kept, not the logits a sampler needs.
        let replay = self
            .last_prompt
            .take()
            .filter(|(k, _)| sampling.is_none() && Some(*k) == key);
        let hits = if replay.is_some() {
            Hits {
                ram: prompt.len(),
                disk: 0,
            }
        } else if use_cache {
            self.pages.restore(prompt, self.session.backend.kv())
        } else {
            Hits::default()
        };
        let mut stats = Stats {
            prompt_tokens: prompt.len(),
            cache: hits,
            finish_reason: "length",
            ..Stats::default()
        };
        let mut pos = hits.total();
        let first = if let Some((_, first)) = replay {
            stats.first_token_reused = true;
            first
        } else {
            self.session
                .prefill(&prompt[pos..], pos, &mut || emit("", &stats))?
        };
        // The replay key always stores the greedy winner.
        let mut token = first;
        if let Some(sampler) = &mut sampling {
            token = sampler.pick(self.session.logits())?;
        }
        pos = prompt.len();
        let decoded = Instant::now();
        stats.ttft_ms = now.elapsed().as_secs_f64() * 1000.;
        let mut stream = self.tokenizer.decode_stream(true);
        let mut text = String::new();
        let mut history = prompt.to_vec();
        let mut predictions = vec![token];
        let mut cursor = 0;
        let mut k = self.window.min(BATCH - 1);
        let mut valid = pos;
        let mut consume = |id: u32, history: &mut Vec<u32>, stats: &mut Stats| -> Result<bool> {
            if self.stops.contains(&id) {
                stats.finish_reason = "stop";
                return Ok(false);
            }
            let piece = stream
                .step(id)
                .map_err(|e| anyhow!("{e}"))?
                .unwrap_or_default();
            history.push(id);
            stats.completion_tokens += 1;
            stats.decode_tps = stats.completion_tokens.saturating_sub(1) as f64
                / decoded.elapsed().as_secs_f64().max(1e-9);
            stats.total_ms = now.elapsed().as_secs_f64() * 1000.;
            let (piece, stop) = stops.push(&piece);
            text.push_str(&piece);
            if stop.is_some() {
                stats.finish_reason = "stop_sequence";
                stats.stop_sequence = stop;
            }
            if !emit(&piece, stats) {
                bail!("cancelled");
            }
            Ok(stats.stop_sequence.is_none() && stats.completion_tokens < cap)
        };
        'decode: loop {
            for id in predictions {
                if !consume(id, &mut history, &mut stats)? {
                    break 'decode;
                }
            }
            if let Some(sampler) = &mut sampling {
                self.session.eval(&[token], valid, Output::All)?;
                token = sampler.pick(self.session.logits())?;
                valid += 1;
                stats.decode_passes += 1;
                predictions = vec![token];
                continue;
            }
            if self.window == 0 {
                // The prompt and cap check above reserves space for the entire chain.
                let passes = self.session.backend.greedy(
                    &self.session.m,
                    first,
                    pos,
                    cap - 1,
                    &mut |id| {
                        valid += 1;
                        stats.decode_passes += 1;
                        consume(id, &mut history, &mut stats)
                    },
                )?;
                // Include an in-flight pass drained after EOS, but never save its KV.
                stats.decode_passes = passes;
                break;
            }
            pos = history.len() - 1;
            let limit = k.min(cap - stats.completion_tokens - 1);
            let guesses = match &mut self.draft {
                Some(d) => draft_tokens(d, &history, &mut cursor, limit)?,
                None => lookup(&history, limit),
            };
            let mut input = vec![history[pos]];
            input.extend(&guesses);
            let actual = self.session.eval(&input, pos, Output::All)?;
            let n = verified(&guesses, &actual);
            valid = pos + 1 + n;
            stats.proposed += guesses.len();
            stats.accepted += n;
            stats.decode_passes += 1;
            if !guesses.is_empty() {
                if n == 0 {
                    k = (k / 2).max(1);
                } else if n == guesses.len() {
                    k = (k + 1).min(self.window).min(BATCH - 1);
                }
            }
            predictions = actual[..=n].to_vec();
        }
        // Held text was the possible start of a stop sequence that never came.
        let rest = stops.finish();
        text.push_str(&rest);
        if !rest.is_empty() && !emit(&rest, &stats) {
            bail!("cancelled");
        }
        // Exclude stale KV slots beyond a rejected proposal or an early EOS.
        if use_cache
            && let Err(e) = self.pages.save(
                &history[..valid.min(history.len())],
                self.session.backend.kv(),
                hits.total(),
                prompt.len(),
            )
        {
            eprintln!("prefix cache write skipped: {e}");
        }
        self.last_prompt = key.map(|k| (k, first));
        stats.total_ms = now.elapsed().as_secs_f64() * 1000.;
        let ids = history.split_off(prompt.len());
        Ok(Run { text, stats, ids })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn block_verification() {
        assert_eq!(lookup(&[1, 2, 3, 4, 1, 2], 2), [3, 4]);
        assert!(lookup(&[1, 2, 3], 4).is_empty());
        assert_eq!(verified(&[3, 4, 5], &[3, 9, 5, 7]), 1);
        assert_eq!(verified(&[3, 4], &[3, 4, 9]), 2);
    }
}
