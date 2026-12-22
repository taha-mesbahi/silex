//! Plan allocations before packing any large matrix. File-backed source pages,
//! allocator overhead and other processes are outside the working-set estimate.
use crate::{
    BATCH,
    model::{Layer, Mlp, Model},
};
use anyhow::{Result, ensure};
use serde::Serialize;

pub const MIB: usize = 1 << 20;
const GIB: usize = 1024 * MIB;

#[derive(Clone, Copy, Serialize)]
pub struct Budget {
    pub physical_bytes: usize,
    pub available_bytes: usize,
    pub budget_bytes: usize,
    pub automatic: bool,
}

#[cfg(target_os = "macos")]
fn system() -> Option<(usize, usize)> {
    use std::process::Command;
    let read = |cmd: &str, args: &[&str]| {
        String::from_utf8(Command::new(cmd).args(args).output().ok()?.stdout).ok()
    };
    let phys = read("/usr/sbin/sysctl", &["-n", "hw.memsize"])?
        .trim()
        .parse()
        .ok()?;
    let stats = read("/usr/bin/vm_stat", &[])?;
    let page: usize = stats
        .lines()
        .next()?
        .split_whitespace()
        .find_map(|s| s.parse().ok())?;
    let count = |key: &str| {
        stats
            .lines()
            .find(|line| line.starts_with(key))?
            .split_whitespace()
            .last()?
            .trim_end_matches('.')
            .parse::<usize>()
            .ok()
    };
    // Speculative pages are included in file-backed memory on Darwin.
    let available = (count("Pages free:")? + count("File-backed pages:")?) * page;
    Some((phys, available))
}

#[cfg(not(target_os = "macos"))]
fn system() -> Option<(usize, usize)> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let value = |key: &str| {
        info.lines()
            .find(|l| l.starts_with(key))?
            .split_whitespace()
            .nth(1)?
            .parse::<usize>()
            .ok()
    };
    Some((value("MemTotal:")? * 1024, value("MemAvailable:")? * 1024))
}

impl Budget {
    pub fn detect(mib: Option<usize>) -> Result<Self> {
        let (physical_bytes, available_bytes) = system().unwrap_or((4 * GIB, 2 * GIB));
        let reserve = (physical_bytes / 32).clamp(256 * MIB, 2 * GIB);
        let limit = physical_bytes / 5 * 4;
        let budget_bytes = match mib {
            Some(n) => {
                ensure!(
                    n > 0 && n <= limit / MIB,
                    "--memory-mib must be between 1 and {} MiB",
                    limit / MIB
                );
                n * MIB
            }
            None => available_bytes
                .saturating_sub(reserve)
                .max(available_bytes / 2)
                .min(limit),
        };
        Ok(Self {
            physical_bytes,
            available_bytes,
            budget_bytes,
            automatic: mib.is_none(),
        })
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Plan {
    pub mode: &'static str,
    pub budget_bytes: usize,
    pub estimated_bytes: usize,
    pub minimum_bytes: usize,
    pub weights_bytes: usize,
    pub resident_weights_bytes: usize,
    pub streamed_layers: usize,
    pub staging_bytes: usize,
    pub expert_slots_per_layer: usize,
    pub expert_count: usize,
    pub kv_bytes: usize,
    pub scratch_and_overhead_bytes: usize,
    pub prefix_ram_bytes: usize,
    pub context: usize,
    pub max_context: usize,
}

pub fn dense_ids(layer: &Layer) -> [usize; 7] {
    let Mlp::Dense([gate, up, down]) = layer.mlp else {
        unreachable!()
    };
    [
        layer.qkv[0],
        layer.qkv[1],
        layer.qkv[2],
        layer.o,
        gate,
        up,
        down,
    ]
}

impl Plan {
    pub fn new(m: &Model, context: usize, budget: usize, ram: usize, metal: bool) -> Result<Self> {
        let c = &m.c;
        let context = context.min(c.max_pos);
        ensure!(context > 0 && context <= 131072, "invalid context length");
        let kv_bytes = c
            .kv_stride()
            .checked_mul(context)
            .ok_or_else(|| anyhow::anyhow!("KV size overflow"))?;
        let vectors = m.vectors.iter().map(|v| v.len() * 4).sum::<usize>();
        let dense = m.matrices.iter().map(|w| w.bytes()).sum::<usize>();
        let work = crate::PREFILL * 4 * (2 * c.width + 2 * c.q() + 2 * c.k() + 2 * c.ff)
            + BATCH * 4 * (c.vocab + 512)
            // Two FP16 planes and group metadata for the widest prompt input.
            + crate::PREFILL * 33 * c.width.max(c.q()).max(c.ff) / 8
            // Prompt attention reads whole chunks of KV slots.
            + if metal { 63 * c.kv_stride() } else { 0 };
        let mut overhead = 128 * MIB + 2 * vectors + work;
        let mut expert_bytes = 0;
        let mut per_slot = 0;
        let mut slots = 0;
        let mut minimum_weights = dense;
        let mut streamed = 0;
        let mut staging = 0;
        let mut resident = dense;
        if c.num_experts > 0 {
            // Reserve enough for the largest possible bank at each layer.
            for l in &m.layers {
                let Mlp::Sparse(bank) = &l.mlp else {
                    unreachable!()
                };
                overhead += bank.router.len() * 8;
                let sizes = bank
                    .sources
                    .iter()
                    .map(|expert| {
                        expert
                            .iter()
                            .map(|s| s.layout(bank.bits).bytes())
                            .sum::<usize>()
                    })
                    .collect::<Vec<_>>();
                per_slot += sizes.iter().max().copied().unwrap_or(0);
                expert_bytes += sizes.iter().sum::<usize>();
            }
            overhead += BATCH
                * 4
                * (c.num_experts + c.num_experts_per_tok * (c.moe_intermediate_size + c.width + 2));
            if metal {
                ensure!(
                    m.metal_experts_supported(),
                    "Metal MoE requires Q4 expert matrices, top-k <= 16 and up to 256 experts"
                );
                minimum_weights += per_slot * c.num_experts_per_tok;
                slots = (budget.saturating_sub(overhead + kv_bytes + dense) / per_slot)
                    .min(c.num_experts);
            } else {
                slots = (2 * c.num_experts_per_tok).min(c.num_experts);
                minimum_weights += per_slot * slots;
                overhead += per_slot; // headroom for speculative CPU prefetch
            }
            resident += slots * per_slot;
        } else if metal && c.depth > 2 {
            let (mut capacity, mut offload) = ([0usize; 7], 0);
            let mut selected = false;
            for (i, l) in m.layers.iter().rev().enumerate() {
                for (j, id) in dense_ids(l).into_iter().enumerate() {
                    let bytes = m.matrices[id].bytes();
                    offload += bytes;
                    capacity[j] = capacity[j].max(bytes);
                }
                let buffers = 2 * capacity.iter().sum::<usize>();
                let need = dense - offload + buffers;
                minimum_weights = minimum_weights.min(need);
                if !selected
                    && dense + overhead + kv_bytes > budget
                    && need + overhead + kv_bytes <= budget
                {
                    selected = true;
                    streamed = i + 1;
                    staging = buffers;
                    resident = dense - offload;
                }
            }
        }
        let minimum_bytes = minimum_weights + overhead + kv_bytes;
        let max_context = (budget
            .saturating_sub(overhead + minimum_weights)
            .min(2 * GIB)
            / c.kv_stride())
        .min(c.max_pos)
        .min(131072);
        let base = resident + staging + overhead + kv_bytes;
        let prefix_ram_bytes = ram.min(budget.saturating_sub(base));
        let mode = if context > max_context || base > budget {
            "blocked"
        } else if streamed > 0 {
            "streamed"
        } else if slots < c.num_experts {
            "expert-cache"
        } else {
            "resident"
        };
        Ok(Self {
            mode,
            budget_bytes: budget,
            estimated_bytes: base + prefix_ram_bytes,
            minimum_bytes,
            weights_bytes: dense + expert_bytes,
            resident_weights_bytes: resident,
            streamed_layers: streamed,
            staging_bytes: staging,
            expert_slots_per_layer: slots,
            expert_count: c.num_experts,
            kv_bytes,
            scratch_and_overhead_bytes: overhead,
            prefix_ram_bytes,
            context,
            max_context,
        })
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.mode != "blocked",
            "model does not fit: budget {} MiB, minimum {} MiB, maximum context under this budget {} tokens (active KV limit 2 GiB). Try silex fit, a smaller --context or --memory-mib with more headroom",
            self.budget_bytes / MIB,
            self.minimum_bytes.div_ceil(MIB),
            self.max_context
        );
        Ok(())
    }
}
