#[cfg(target_os = "macos")]
mod apple;
mod cache;
mod cpu;
#[cfg(feature = "cuda")]
mod cuda;
mod engine;
mod http;
mod hub;
mod model;
mod moe;
#[cfg(feature = "vulkan")]
mod vulkan;
mod weights;

use anyhow::{Context, Result, anyhow, ensure};
use clap::{Parser, Subcommand};
use engine::{Device, Engine, Message, Session, chat};
use model::Model;
use serde_json::json;
use std::io::Write;
use weights::Precision;

const BATCH: usize = 32;
#[derive(Clone, Copy, PartialEq)]
enum Output {
    CacheOnly,
    Last,
    All,
}
trait Backend: Send {
    fn kv(&mut self) -> &mut [u8];
    /// Populate KV and choose whether to evaluate the vocabulary projection.
    fn forward(&mut self, m: &Model, ids: &[u32], start: usize, output: Output)
    -> Result<Vec<u32>>;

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
    #[arg(long, default_value = "qwen", global = true)]
    model: String,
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
        let path = hub::resolve(&self.model)?;
        let tok = std::fs::read(path.join("tokenizer.json")).context("read tokenizer.json")?;
        let tokenizer = tokenizers::Tokenizer::from_bytes(&tok).map_err(|e| anyhow!("{e}"))?;
        let mut session = Session::load(&path, self.precision, self.backend, self.context)?;
        let draft = match &self.draft {
            Some(id) => {
                ensure!(self.speculate > 0, "--draft requires speculation");
                let dir = hub::resolve(id)?;
                ensure!(
                    std::fs::read(dir.join("tokenizer.json"))? == tok,
                    "incompatible draft tokenizer"
                );
                let d = Session::load(&dir, Precision::Q4, self.backend, session.context)?;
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
            self.ram_mib.saturating_mul(1 << 20),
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
            name: hub::label(&self.model),
            stops,
            window: self.speculate,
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
        self.encode(&chat(&[Message {
            role: "user".into(),
            content: p.into(),
        }])?)
    }
    pub fn info(&self) -> serde_json::Value {
        let m = &self.session.m;
        let count = |bits| m.matrices.iter().filter(|x| x.bits == bits).count();
        let bytes: usize = m
            .matrices
            .iter()
            .map(|x| x.rows * x.cols / 64 * (2 * x.bits + 1) * 4)
            .sum();
        json!({"model":self.name,"backend":self.session.device,"context":self.session.context,
            "q4":count(4),"q8":count(8),"matrix_bytes":bytes,"kv_bytes_per_token":m.c.kv_stride(),
            "speculate":self.window,"draft":self.draft.is_some(),"version":env!("CARGO_PKG_VERSION")})
    }
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Action::Pull { id } = &cli.command {
        return hub::pull(id);
    }
    let mut engine = cli.engine()?;
    match cli.command {
        Action::Pull { .. } => unreachable!(),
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
        } => {
            let ids = engine.prompt(&prompt, raw)?;
            let result = engine.run(&ids, max_tokens, true, |piece, _| {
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
            let warmup = engine.run(&ids, max_tokens, reuse, |_, _| true)?;
            for i in 1..=runs {
                let result = engine.run(&ids, max_tokens, reuse, |_, _| true)?;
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
