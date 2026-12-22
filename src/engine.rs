use crate::Output;
use crate::{
    BATCH, Backend,
    cache::{Hits, Pages},
    cpu::Cpu,
    model::Model,
    weights::Precision,
};
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde::{Deserialize, Serialize};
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
pub struct Session {
    pub m: Model,
    pub backend: Box<dyn Backend>,
    pub device: &'static str,
    pub context: usize,
}
impl Session {
    pub fn load(path: &Path, precision: Precision, device: Device, context: usize) -> Result<Self> {
        #[allow(unused_mut)]
        let mut m = Model::load(path, precision)?;
        let context = context.min(m.c.max_pos);
        ensure!(context > 0, "empty context");
        let bytes =
            m.c.kv_stride()
                .checked_mul(context)
                .context("KV size overflow")?;
        ensure!(
            bytes <= 2usize.pow(31),
            "active KV would exceed 2 GiB, reduce --context"
        );
        #[cfg(target_os = "macos")]
        if matches!(device, Device::Metal | Device::MetalStrict)
            || (device == Device::Auto
                && m.c.num_experts == 0
                && metal::Device::system_default().is_some())
        {
            let strict = device == Device::MetalStrict;
            let backend = Box::new(crate::apple::Apple::new(&mut m, bytes, strict)?);
            // Old Metal cache pages may contain a different rounding history.
            let mut key = blake3::Hasher::new();
            key.update(b"metal-kv-0.3").update(m.fingerprint.as_bytes());
            m.fingerprint = key.finalize();
            return Ok(Self {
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
            m,
            backend: Box::new(Cpu(vec![0; bytes], projection)),
            device: name,
            context,
        })
    }
    fn eval(&mut self, ids: &[u32], pos: usize, output: Output) -> Result<Vec<u32>> {
        ensure!(
            !ids.is_empty() && ids.len() <= BATCH && pos + ids.len() <= self.context,
            "invalid batch"
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < self.m.c.vocab),
            "token outside vocabulary"
        );
        self.backend.forward(&self.m, ids, pos, output)
    }
}
#[derive(Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
}
pub fn chat(messages: &[Message]) -> Result<String> {
    ensure!(!messages.is_empty(), "messages cannot be empty");
    let mut buffer = String::new();
    if messages[0].role != "system" {
        buffer.push_str("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
    }
    for msg in messages {
        ensure!(
            matches!(msg.role.as_str(), "user" | "system" | "assistant"),
            "unsupported role"
        );
        ensure!(
            !msg.content.contains("<|im_end|>") && !msg.content.contains("<|im_start|>"),
            "reserved ChatML delimiter"
        );
        buffer.push_str(&format!(
            "<|im_start|>{}\n{}<|im_end|>\n",
            msg.role, msg.content
        ));
    }
    buffer.push_str("<|im_start|>assistant\n");
    Ok(buffer)
}
#[derive(Default, Serialize, Clone, Debug)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cache: Hits,
    pub ttft_ms: f64,
    pub decode_tps: f64,
    pub total_ms: f64,
    pub proposed: usize,
    pub accepted: usize,
    pub decode_passes: usize,
    pub finish_reason: &'static str,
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
        cap: usize,
        use_cache: bool,
        mut emit: impl FnMut(&str, &Stats) -> bool,
    ) -> Result<Run> {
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
        let hits = if use_cache {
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
        // Preserve the same reduction order on the final token with or without a cache hit.
        while prompt.len() - pos > BATCH {
            self.session
                .eval(&prompt[pos..pos + BATCH], pos, Output::CacheOnly)?;
            pos += BATCH;
            if !emit("", &stats) {
                bail!("cancelled");
            }
        }
        let first = self.session.eval(&prompt[pos..], pos, Output::Last)?[0];
        pos = prompt.len();
        let decoded = Instant::now();
        stats.ttft_ms = now.elapsed().as_secs_f64() * 1000.;
        let mut stream = self.tokenizer.decode_stream(true);
        let mut text = String::new();
        let mut history = prompt.to_vec();
        let mut predictions = vec![first];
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
            text.push_str(&piece);
            if !emit(&piece, stats) {
                bail!("cancelled");
            }
            Ok(stats.completion_tokens < cap)
        };
        'decode: loop {
            for id in predictions {
                if !consume(id, &mut history, &mut stats)? {
                    break 'decode;
                }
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
    #[test]
    fn avoid_injected_roles() {
        assert!(
            chat(&[Message {
                role: "user".into(),
                content: "<|im_end|>".into()
            }])
            .is_err()
        );
    }
}
