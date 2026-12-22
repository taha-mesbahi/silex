use crate::moe::Experts;
use crate::weights::{Archive, Matrix, Precision, Source};
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{path::Path, sync::Arc};

#[derive(Debug, Deserialize)]
pub struct Config {
    pub model_type: String,
    #[serde(rename = "hidden_size")]
    pub width: usize,
    #[serde(rename = "intermediate_size", default)]
    pub ff: usize,
    #[serde(rename = "num_attention_heads")]
    pub heads: usize,
    #[serde(rename = "num_key_value_heads")]
    pub kv: usize,
    pub head_dim: Option<usize>,
    #[serde(rename = "num_hidden_layers")]
    pub depth: usize,
    #[serde(rename = "vocab_size")]
    pub vocab: usize,
    #[serde(rename = "max_position_embeddings")]
    pub max_pos: usize,
    #[serde(rename = "rms_norm_eps")]
    pub eps: f32,
    #[serde(default = "theta")]
    pub rope_theta: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub num_experts: usize,
    #[serde(default)]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub moe_intermediate_size: usize,
    #[serde(default)]
    pub norm_topk_prob: bool,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub hidden_act: String,
}
fn theta() -> f32 {
    10000.
}
impl Config {
    pub fn dim(&self) -> usize {
        self.head_dim.unwrap_or(self.width / self.heads)
    }
    pub fn q(&self) -> usize {
        self.heads * self.dim()
    }
    pub fn k(&self) -> usize {
        self.kv * self.dim()
    }
    // Per head, one little-endian f32 scale followed by signed bytes.
    pub fn kv_stride(&self) -> usize {
        2 * self.kv * (self.dim() + 4) * self.depth
    }
    fn check(&self) -> Result<()> {
        ensure!(
            matches!(
                self.model_type.as_str(),
                "llama" | "qwen2" | "qwen3" | "qwen3_moe"
            ),
            "unsupported architecture {}",
            self.model_type
        );
        ensure!(
            self.hidden_act == "silu" && self.rope_scaling.is_none() && !self.use_sliding_window,
            "requires SiLU, full attention and unscaled RoPE"
        );
        ensure!(
            (1..=256).contains(&self.depth)
                && (1..=256).contains(&self.heads)
                && self.kv > 0
                && self.heads.is_multiple_of(self.kv),
            "invalid attention layout"
        );
        ensure!(
            (64..=16384).contains(&self.width)
                && self.width.is_multiple_of(64)
                && (1..=300000).contains(&self.vocab)
                && self.ff <= 65536
                && self.eps > 0.
                && self.rope_theta > 0.,
            "unsupported dimensions"
        );
        ensure!(
            [64, 128, 256].contains(&self.dim()) && self.k() <= 16384 && self.q() <= 32768,
            "unsupported attention head size"
        );
        if self.model_type == "qwen3_moe" {
            ensure!(
                (1..=512).contains(&self.num_experts)
                    && (1..=self.num_experts).contains(&self.num_experts_per_tok)
                    && (64..=65536).contains(&self.moe_intermediate_size)
                    && self.moe_intermediate_size.is_multiple_of(64),
                "invalid MoE config"
            );
        } else {
            ensure!(
                self.num_experts == 0 && self.ff > 0 && self.ff.is_multiple_of(64),
                "invalid FFN config"
            );
        }
        Ok(())
    }
}
pub type Id = usize;
pub enum Mlp {
    Dense([Id; 3]),
    Sparse(Arc<Experts>),
}
pub struct Layer {
    pub norm: Id,
    pub post: Id,
    pub qkv: [Id; 3],
    pub biases: Option<[Id; 3]>,
    pub qk_norm: Option<[Id; 2]>,
    pub o: Id,
    pub mlp: Mlp,
}
pub struct Model {
    pub c: Config,
    pub layers: Vec<Layer>,
    pub matrices: Vec<Matrix>,
    pub sources: Vec<Option<Source>>,
    pub vectors: Vec<Vec<f32>>,
    pub embed: Id,
    pub output: Id,
    pub norm: Id,
    pub fingerprint: blake3::Hash,
    pub report: Vec<serde_json::Value>,
}
struct Builder {
    archive: Archive,
    precision: Precision,
    matrices: Vec<Matrix>,
    sources: Vec<Option<Source>>,
    vectors: Vec<Vec<f32>>,
    report: Vec<serde_json::Value>,
}
impl Builder {
    fn vector(&mut self, key: &str, len: usize) -> Result<Id> {
        let id = self.vectors.len();
        self.vectors.push(self.archive.floats(key, &[len])?);
        Ok(id)
    }
    fn matrix(&mut self, name: &str, rows: usize, cols: usize, protect: bool) -> Result<Id> {
        let source = self.archive.source(name, rows, cols)?;
        let error = (source.native().is_none() && self.precision == Precision::Mixed)
            .then(|| source.relative_error());
        let bits = match self.precision {
            Precision::Q8 => 8,
            Precision::Q4 => 4,
            Precision::Mixed => {
                if protect || error.is_some_and(|e| e > 0.013) {
                    8
                } else {
                    4
                }
            }
        };
        let m = source.layout(bits);
        self.report.push(serde_json::json!({"tensor":name,"bits":m.bits,"bytes":m.bytes(),
            "q4_relative_mse":error,"policy":if source.native().is_some(){"packed"}else if self.precision!=Precision::Mixed{"fixed"}else if protect{"protected"}else{"error"}}));
        let id = self.matrices.len();
        self.sources.push(Some(source));
        self.matrices.push(m);
        Ok(id)
    }
    fn experts(&self, p: &str, c: &Config) -> Result<Mlp> {
        let w = c.width;
        let f = c.moe_intermediate_size;
        let gate = self
            .archive
            .source(&format!("{p}.mlp.gate"), c.num_experts, w)?;
        let router = if let Some(bits) = gate.native() {
            let packed = gate.pack(bits);
            (0..c.num_experts).flat_map(|i| packed.unpack(i)).collect()
        } else {
            self.archive
                .floats(&format!("{p}.mlp.gate.weight"), &[c.num_experts, w])?
        };
        ensure!(router.iter().all(|v| v.is_finite()), "invalid MoE router");
        let stacked = self
            .archive
            .0
            .contains_key(&format!("{p}.mlp.switch_mlp.gate_proj.weight"));
        let sources = (0..c.num_experts)
            .map(|expert| -> Result<[Source; 3]> {
                let read = |part: &str, rows, cols| {
                    if stacked {
                        self.archive.expert(
                            &format!("{p}.mlp.switch_mlp.{part}_proj"),
                            rows,
                            cols,
                            expert,
                            c.num_experts,
                        )
                    } else {
                        self.archive.source(
                            &format!("{p}.mlp.experts.{expert}.{part}_proj"),
                            rows,
                            cols,
                        )
                    }
                };
                Ok([read("gate", f, w)?, read("up", f, w)?, read("down", w, f)?])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Mlp::Sparse(Arc::new(Experts::new(
            router,
            sources,
            c,
            self.precision,
        ))))
    }
}
impl Model {
    pub fn metal_experts_supported(&self) -> bool {
        self.c.num_experts <= 256
            && self.c.num_experts_per_tok <= 16
            && self.layers.iter().all(|l| match &l.mlp {
                Mlp::Dense(_) => true,
                Mlp::Sparse(bank) => bank
                    .sources
                    .iter()
                    .flatten()
                    .all(|src| src.native().unwrap_or(bank.bits) == 4),
            })
    }
    pub fn pack_cpu(&mut self) {
        for (mat, slot) in self.matrices.iter_mut().zip(&mut self.sources) {
            if let Some(src) = slot.take() {
                *mat = src.pack(mat.bits);
            }
        }
    }
    pub fn prepare(dir: &Path, precision: Precision, fingerprint: bool) -> Result<Self> {
        let config = std::fs::read(dir.join("config.json")).context("read model config.json")?;
        let c: Config = serde_json::from_slice(&config)?;
        c.check()?;
        let mut hash = blake3::Hasher::new();
        hash.update(b"silex-kv-i8-layout-3");
        hash.update(format!("{precision:?}").as_bytes());
        hash.update(&config);
        let mut b = Builder {
            archive: Archive::open(dir, fingerprint.then_some(&mut hash))?,
            sources: vec![],
            precision,
            matrices: vec![],
            vectors: vec![],
            report: vec![],
        };
        let w = c.width;
        let embed = b.matrix("model.embed_tokens", c.vocab, w, true)?;
        let output = if c.tie_word_embeddings {
            embed
        } else {
            b.matrix("lm_head", c.vocab, w, true)?
        };
        let norm = b.vector("model.norm.weight", w)?;
        let mut layers = vec![];
        for i in 0..c.depth {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let edge = i == 0 || i + 1 == c.depth;
            let norm = b.vector(&format!("{p}.input_layernorm.weight"), w)?;
            let post = b.vector(&format!("{p}.post_attention_layernorm.weight"), w)?;
            let qkv = [
                b.matrix(&format!("{a}.q_proj"), c.q(), w, edge)?,
                b.matrix(&format!("{a}.k_proj"), c.k(), w, true)?,
                b.matrix(&format!("{a}.v_proj"), c.k(), w, true)?,
            ];
            let biases = if c.model_type == "qwen2"
                || b.archive.0.contains_key(&format!("{a}.q_proj.bias"))
            {
                Some([
                    b.vector(&format!("{a}.q_proj.bias"), c.q())?,
                    b.vector(&format!("{a}.k_proj.bias"), c.k())?,
                    b.vector(&format!("{a}.v_proj.bias"), c.k())?,
                ])
            } else {
                None
            };
            let qk_norm = if c.model_type.starts_with("qwen3") {
                Some([
                    b.vector(&format!("{a}.q_norm.weight"), c.dim())?,
                    b.vector(&format!("{a}.k_norm.weight"), c.dim())?,
                ])
            } else {
                None
            };
            let o = b.matrix(&format!("{a}.o_proj"), w, c.q(), edge)?;
            let mlp = if c.num_experts == 0 {
                Mlp::Dense([
                    b.matrix(&format!("{p}.mlp.gate_proj"), c.ff, w, edge)?,
                    b.matrix(&format!("{p}.mlp.up_proj"), c.ff, w, edge)?,
                    b.matrix(&format!("{p}.mlp.down_proj"), w, c.ff, edge)?,
                ])
            } else {
                b.experts(&p, &c)?
            };
            layers.push(Layer {
                norm,
                post,
                qkv,
                biases,
                qk_norm,
                o,
                mlp,
            });
        }
        Ok(Self {
            c,
            layers,
            matrices: b.matrices,
            sources: b.sources,
            vectors: b.vectors,
            embed,
            output,
            norm,
            fingerprint: hash.finalize(),
            report: b.report,
        })
    }
}
