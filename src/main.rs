#[cfg(target_os = "macos")]
mod apple;
mod cache;
mod chat;
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod engine;
mod fit;
mod http;
mod hub;
mod memory;
mod model;
mod moe;
mod sampling;
#[cfg(feature = "vulkan")]
mod vulkan;
mod weights;

use anyhow::{Context, Result, anyhow, ensure};
use chat::{Message, Stopper};
use clap::{Parser, Subcommand};
use engine::{Ask, Device, Engine, Session};
use memory::{Budget, MIB};
use model::Model;
use sampling::Sampling;
use serde_json::json;
use std::io::Write;
use weights::Precision;

const BATCH: usize = 32;
const PREFILL: usize = 64;
#[derive(Clone, Copy, PartialEq)]
enum Output {
    CacheOnly,
    Last,
    All,
}
trait Backend: Send {
    fn prompt_batch(&self) -> usize {
        BATCH
    }
    fn expert_cache(&self) -> Option<(u64, u64)> {
        None
    }
    /// Arithmetic used for prompt projections. Part of the prefix cache key.
    fn prompt_kernel(&self) -> &'static str {
        "simd"
    }
    fn kv(&mut self) -> &mut [u8];
    /// Logits left by the last `Last` pass or single-token `All` pass.
    fn logits(&self, vocab: usize) -> &[f32];
    /// Populate KV and choose whether to evaluate the vocabulary projection.
    fn forward(&mut self, m: &Model, ids: &[u32], start: usize, output: Output)
    -> Result<Vec<u32>>;

    /// Evaluate a prompt and return the token that follows it. `live` runs
    /// after each page and cancels the request when it returns false.
    fn prefill(
        &mut self,
        m: &Model,
        ids: &[u32],
        start: usize,
        live: &mut dyn FnMut() -> bool,
    ) -> Result<u32> {
        let mut done = 0;
        while ids.len() - done > BATCH {
            let page = prompt_page(ids.len() - done, self.prompt_batch());
            self.forward(m, &ids[done..done + page], start + done, Output::CacheOnly)?;
            done += page;
            ensure!(live(), "cancelled");
        }
        Ok(self.forward(m, &ids[done..], start + done, Output::Last)?[0])
    }

    /// Consume committed tokens one by one. Return the number of submitted passes.
    fn greedy(
        &mut self,
        m: &Model,
        mut id: u32,
        start: usize,
        steps: usize,
        emit: &mut dyn FnMut(u32) -> Result<bool>,
    ) -> Result<usize> {
        for step in 0..steps {
            id = self.forward(m, &[id], start + step, Output::All)?[0];
            if !emit(id)? {
                return Ok(step + 1);
            }
        }
        Ok(steps)
    }
}
/// Wide pages while they fit, then one smaller page. The remainder never
/// exceeds `BATCH`, so the last token keeps the same reduction order with or
/// without a cache hit.
fn prompt_page(left: usize, wide: usize) -> usize {
    if left > wide { wide } else { BATCH }
}
fn argmax(x: &[f32]) -> Result<u32> {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        ensure!(v.is_finite(), "non-finite logit");
        if v > x[best] {
            best = i;
        }
    }
    Ok(best as u32)
}
#[derive(Parser)]
#[command(version, about = "Silex · local mixed-precision inference")]
struct Cli {
    #[command(subcommand)]
    command: Action,
    /// Downloaded preset name or path to a local model directory
    #[arg(long, global = true)]
    model: Option<String>,
    /// Working-set target including weights, activations, KV and prefix RAM (default: automatic)
    #[arg(long, global = true)]
    memory_mib: Option<usize>,
    #[arg(long, value_enum, default_value = "auto", global = true)]
    backend: Device,
    /// Precision policy for floating point matrices. Packed weights retain their format.
    #[arg(long, value_enum, default_value = "mixed", global = true)]
    precision: Precision,
    #[arg(long, default_value_t = 4096, global = true)]
    context: usize,
    /// Maximum proposed tokens per pass, 0 disables speculation
    #[arg(long, default_value_t = 4, global = true)]
    speculate: usize,
    /// Optional draft checkpoint, must have an identical tokenizer.json
    #[arg(long, global = true)]
    draft: Option<String>,
    /// Let hybrid models such as Qwen3-8B write their reasoning first
    #[arg(long, global = true)]
    think: bool,
    /// Budget for reusable KV pages in memory, separate from the active context
    #[arg(long, default_value_t = 64, global = true)]
    ram_mib: usize,
    /// Disk page budget. Set to 0 to avoid persisting KV data.
    #[arg(long, default_value_t = 256, global = true)]
    disk_mib: u64,
}
#[derive(Subcommand)]
enum Action {
    /// Fetch and verify a pinned Hugging Face model
    Pull {
        #[arg(default_value = "qwen")]
        id: String,
    },
    /// Estimate memory from local headers or list available presets without downloading them
    Fit {
        id: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Show per-tensor decisions as JSON
    Inspect,
    /// Generate a single reply
    Run {
        prompt: String,
        #[arg(long, default_value_t = 128)]
        max_tokens: usize,
        #[arg(long)]
        raw: bool,
        #[arg(long)]
        json: bool,
        /// 0 keeps the most likely token. Higher values vary the reply.
        #[arg(long, default_value_t = 0.)]
        temperature: f32,
        #[arg(long, default_value_t = 1.)]
        top_p: f32,
        /// Repeat a sampled reply
        #[arg(long)]
        seed: Option<u64>,
        /// End the reply before this text. Can be repeated.
        #[arg(long)]
        stop: Vec<String>,
    },
    /// One warmup, then a JSON line per measured sample
    Bench {
        prompt: String,
        #[arg(long, default_value_t = 96)]
        max_tokens: usize,
        #[arg(long, default_value_t = 5)]
        runs: usize,
        #[arg(long)]
        reuse: bool,
        #[arg(long)]
        raw: bool,
    },
    /// Serve the chat and streaming text APIs on loopback
    Serve {
        #[arg(long, default_value_t = 8787)]
        port: u16,
        /// Open the default browser once the local listener is ready
        #[arg(long)]
        open: bool,
    },
}
impl Cli {
    fn engine(&self) -> Result<Engine> {
        ensure!(
            self.speculate < BATCH && self.context <= 131072 && self.context > 0,
            "invalid context or speculation window"
        );
        let model = self.model.as_deref().unwrap_or("qwen");
        let budget = Budget::detect(self.memory_mib)?;
        let path = hub::resolve(model)?;
        let tok = std::fs::read(path.join("tokenizer.json")).context("read tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_bytes(&tok).map_err(|e| anyhow!("{e}"))?;
        let mut session = Session::load(
            &path,
            self.precision,
            self.backend,
            self.context,
            budget.budget_bytes,
            self.ram_mib.saturating_mul(MIB),
            self.disk_mib > 0,
        )?;
        let draft = match &self.draft {
            Some(id) => {
                ensure!(self.speculate > 0, "--draft requires speculation");
                let dir = hub::resolve(id)?;
                ensure!(
                    std::fs::read(dir.join("tokenizer.json"))? == tok,
                    "incompatible draft tokenizer"
                );
                let d = Session::load(
                    &dir,
                    Precision::Q4,
                    self.backend,
                    session.context,
                    budget
                        .budget_bytes
                        .saturating_sub(session.plan.estimated_bytes),
                    0,
                    false,
                )?;
                ensure!(
                    d.m.c.vocab == session.m.c.vocab,
                    "incompatible draft vocabulary"
                );
                session.context = d.context;
                Some(d)
            }
            None => None,
        };
        let pages = cache::Pages::new(
            hub::home()?.join("prefix-v1"),
            session.plan.prefix_ram_bytes,
            self.disk_mib.saturating_mul(1 << 20),
            session.m.c.kv_stride(),
            session.m.fingerprint,
            session.device,
        )?;
        let stops = [
            "<|im_end|>",
            "<|endoftext|>",
            "</s>",
            "<|eot_id|>",
            "<|end_of_text|>",
        ]
        .iter()
        .filter_map(|s| tokenizer.token_to_id(s))
        .collect();
        Ok(Engine {
            session,
            draft,
            pages,
            tokenizer,
            name: hub::label(model),
            stops,
            window: self.speculate,
            last_prompt: None,
            hybrid: chat::thinks(&path),
            think: self.think,
        })
    }
}
impl Engine {
    fn prompt(&self, p: &str, raw: bool) -> Result<Vec<u32>> {
        if raw {
            return self.encode(p);
        }
        ensure!(
            self.tokenizer.token_to_id("<|im_start|>").is_some(),
            "use --raw for non-ChatML tokenizers"
        );
        self.chat(
            &[Message {
                role: "user".into(),
                content: p.into(),
            }],
            None,
        )
    }
    /// `think` overrides the startup choice. Other models ignore it.
    pub fn chat(&self, messages: &[Message], think: Option<bool>) -> Result<Vec<u32>> {
        let thinking = self.hybrid.then(|| think.unwrap_or(self.think));
        self.encode(&chat::prompt(messages, thinking)?)
    }
    pub fn info(&self) -> serde_json::Value {
        let m = &self.session.m;
        let count = |bits| {
            let mut n = m.matrices.iter().filter(|x| x.bits == bits).count();
            for layer in &m.layers {
                if let model::Mlp::Sparse(bank) = &layer.mlp {
                    n += bank
                        .sources
                        .iter()
                        .flatten()
                        .filter(|s| s.native().unwrap_or(bank.bits) == bits)
                        .count();
                }
            }
            n
        };
        let bytes = self.session.plan.weights_bytes;
        let routing = self
            .session
            .backend
            .expert_cache()
            .map(|(selections, uploads)| json!({"selections":selections,"uploads":uploads}));
        json!({"expert_cache":routing,"memory":self.session.plan,"draft_memory":self.draft.as_ref().map(|d|&d.plan),"model":self.name,"backend":self.session.device,"prompt_kernel":self.session.backend.prompt_kernel(),"context":self.session.context,
            "q4":count(4),"q8":count(8),"matrix_bytes":bytes,"kv_bytes_per_token":m.c.kv_stride(),
            "speculate":self.window,"draft":self.draft.is_some(),"version":env!("CARGO_PKG_VERSION")})
    }
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Action::Pull { id } = &cli.command {
        return hub::pull(id);
    }
    if let Action::Fit { id, json } = &cli.command {
        return fit::report(&cli, id.as_deref(), *json);
    }
    let mut engine = cli.engine()?;
    match cli.command {
        Action::Pull { .. } | Action::Fit { .. } => unreachable!(),
        Action::Inspect => println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"summary":engine.info(),"matrices":engine.session.m.report})
            )?
        ),
        Action::Serve { port, open } => {
            ensure!(
                engine.tokenizer.token_to_id("<|im_start|>").is_some(),
                "chat requires a ChatML tokenizer"
            );
            tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()?
                .block_on(http::serve(engine, port, open))?;
        }
        Action::Run {
            prompt,
            max_tokens,
            raw,
            json,
            temperature,
            top_p,
            seed,
            stop,
        } => {
            let ids = engine.prompt(&prompt, raw)?;
            let ask = Ask {
                cap: max_tokens,
                cache: true,
                sampling: Sampling::new(temperature, top_p, seed)?,
                stops: Stopper::new(stop)?,
            };
            let result = engine.run(&ids, ask, |piece, _| {
                if !json {
                    print!("{piece}");
                    return std::io::stdout().flush().is_ok();
                }
                true
            })?;
            if json {
                println!(
                    "{}",
                    json!({"engine":engine.info(),"text":result.text,"ids":result.ids,"metrics":result.stats})
                );
            } else {
                println!();
                eprintln!("{}", serde_json::to_string(&result.stats)?);
            }
        }
        Action::Bench {
            prompt,
            max_tokens,
            runs,
            reuse,
            raw,
        } => {
            let ids = engine.prompt(&prompt, raw)?;
            ensure!(runs > 0, "runs must be positive");
            let warmup = engine.run(&ids, Ask::greedy(max_tokens, reuse), |_, _| true)?;
            for i in 1..=runs {
                let result = engine.run(&ids, Ask::greedy(max_tokens, reuse), |_, _| true)?;
                ensure!(
                    result.ids == warmup.ids,
                    "inconsistent greedy tokens in sample {i}"
                );
                println!(
                    "{}",
                    json!({"engine":engine.info(),"sample":i,"metrics":result.stats,"ids":result.ids})
                );
            }
        }
    }
    Ok(())
}
