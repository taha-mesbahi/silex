//! A fully resident bank needs no host synchronization. With a smaller
//! budget, keep recently selected experts in a fixed number of slots.
use super::*;
use crate::{model::Config, moe::Experts};
use std::sync::Mutex;

pub(super) fn source(c: &Config) -> String {
    format!(
        "\n#define EXPERTS {}u\n#define TOPK {}u\n#define EXPERT_FF {}u\n#define RENORM {}\n{}",
        c.num_experts,
        c.num_experts_per_tok,
        c.moe_intermediate_size,
        c.norm_topk_prob,
        include_str!("experts.metal")
    )
}

pub(super) struct Banks {
    pub paged: bool,
    pub max_batch: usize,
    logits: Pipeline,
    select: Pipeline,
    up: Pipeline,
    down: Pipeline,
    reduce: Pipeline,
    scores: Buffer,
    choices: Buffer,
    hidden: Buffer,
    parts: Buffer,
    routers: Vec<Buffer>,
    weights: Vec<Buffer>,
    // Maps physical slot to (expert, most recent batch).
    cache: Vec<Mutex<Cache>>,
    width: usize,
    ff: usize,
    count: usize,
    k: usize,
}

struct Cache {
    selections: u64,
    uploads: u64,
    clock: u64,
    slots: Vec<(usize, u64)>,
}
impl Cache {
    fn assign(&mut self, choices: &mut [[u32; 2]]) -> Vec<(usize, usize)> {
        self.clock += 1;
        self.selections += choices.len() as u64;
        let mut misses = vec![];
        // Pin all hits before selecting eviction victims. Repeated choices
        // in a batch share one slot and never evict each other.
        for (id, age) in &mut self.slots {
            if choices.iter().any(|c| c[0] as usize == *id) {
                *age = self.clock;
            }
        }
        for entry in choices {
            let id = entry[0] as usize;
            let index = self
                .slots
                .iter()
                .position(|&(v, _)| v == id)
                .unwrap_or_else(|| {
                    let i = self
                        .slots
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, (_, age))| age)
                        .unwrap()
                        .0;
                    assert_ne!(self.slots[i].1, self.clock);
                    self.slots[i] = (id, self.clock);
                    misses.push((i, id));
                    i
                });
            entry[0] = index as u32;
        }
        self.uploads += misses.len() as u64;
        misses
    }
}
fn load(buffer: &Buffer, slot: usize, bank: &Experts, id: usize) -> Result<()> {
    for (j, src) in bank.sources[id].iter().enumerate() {
        let m = src.layout(4);
        staging::fill(buffer, (slot * 3 + j) * (m.bytes() / 4), src, &m)?;
    }
    Ok(())
}
impl Banks {
    pub(super) fn totals(&self) -> (u64, u64) {
        self.cache.iter().fold((0, 0), |(requests, loads), entry| {
            let c = entry.lock().unwrap();
            (requests + c.selections, loads + c.uploads)
        })
    }
    pub(super) fn new(
        d: &DeviceRef,
        m: &Model,
        slots: usize,
        compile: &impl Fn(&str) -> Result<Pipeline>,
    ) -> Result<Self> {
        let c = &m.c;
        let count = c.num_experts;
        let k = c.num_experts_per_tok;
        let ff = c.moe_intermediate_size;
        let width = c.width;
        let bytes = slots * 3 * (width / 64) * ff * 36;
        ensure!(
            bytes as u64 <= d.max_buffer_length() && bytes / 4 <= u32::MAX as usize,
            "expert buffer too large"
        );
        let paged = slots < count;
        let mut routers = Vec::new();
        let mut weights = Vec::new();
        let mut cache = Vec::new();
        for l in &m.layers {
            let Mlp::Sparse(bank) = &l.mlp else {
                unreachable!()
            };
            routers.push(d.new_buffer_with_data(
                bank.router.as_ptr().cast(),
                (count * width * 4) as u64,
                STORAGE,
            ));
            let buffer = d.new_buffer(bytes as u64, STORAGE);
            if !paged {
                for id in 0..count {
                    load(&buffer, id, bank, id)?;
                }
            }
            weights.push(buffer);
            cache.push(Mutex::new(Cache {
                clock: 0,
                selections: 0,
                uploads: 0,
                slots: vec![(usize::MAX, 0); slots],
            }));
        }
        let alloc = |size: usize| d.new_buffer((BATCH * size * 4) as u64, STORAGE);
        Ok(Self {
            paged,
            max_batch: if paged { (slots / k).min(BATCH) } else { BATCH },
            logits: compile("route_logits")?,
            select: compile("route_select")?,
            up: compile("expert_up")?,
            down: compile("expert_down")?,
            reduce: compile("expert_reduce")?,
            scores: alloc(count),
            choices: alloc(k * 2),
            hidden: alloc(k * ff),
            parts: alloc(k * width),
            routers,
            weights,
            cache,
            width,
            ff,
            count,
            k,
        })
    }
    pub(super) fn route(
        &self,
        e: &ComputeCommandEncoderRef,
        n: &Buffer,
        layer: usize,
        batch: usize,
    ) {
        bind(e, &self.logits, &[&self.routers[layer], n, &self.scores]);
        e.dispatch_thread_groups(size(self.count, batch), size(32, 1));
        bind(e, &self.select, &[&self.scores, &self.choices]);
        e.dispatch_thread_groups(size(batch, 1), size(32, 1));
    }
    pub(super) fn prepare(&self, bank: &Experts, layer: usize, batch: usize) -> Result<()> {
        let mut cache = self.cache[layer].lock().unwrap();
        // route_select has completed and the next command is not yet encoded.
        let choices = unsafe {
            std::slice::from_raw_parts_mut(
                self.choices.contents().cast::<[u32; 2]>(),
                batch * self.k,
            )
        };
        ensure!(
            choices
                .iter()
                .all(|c| (c[0] as usize) < self.count && f32::from_bits(c[1]).is_finite()),
            "invalid expert routing"
        );
        let misses = cache.assign(choices);
        for &(_, id) in &misses {
            for src in &bank.sources[id] {
                src.prefetch();
            }
        }
        // Slot offsets are disjoint. All previous readers completed at the route fence.
        let result = misses
            .par_iter()
            .try_for_each(|&(slot, id)| load(&self.weights[layer], slot, bank, id));
        if result.is_err() {
            // A partial read must never become a valid cache hit.
            for (slot, _) in misses {
                cache.slots[slot] = (usize::MAX, 0);
            }
        }
        result
    }
    pub(super) fn execute(
        &self,
        e: &ComputeCommandEncoderRef,
        n: &Buffer,
        x: &Buffer,
        layer: usize,
        batch: usize,
    ) {
        let rows = DECODE_GROUPS * decode_rows(self.width);
        let threads = size(DECODE_GROUPS * 32, 1);
        bind(
            e,
            &self.up,
            &[&self.weights[layer], n, &self.choices, &self.hidden],
        );
        e.dispatch_thread_groups(size(self.ff / (rows / 2), batch * self.k), threads);
        bind(
            e,
            &self.down,
            &[
                &self.weights[layer],
                &self.hidden,
                &self.choices,
                &self.parts,
            ],
        );
        e.dispatch_thread_groups(size(self.width / rows, batch * self.k), threads);
        bind(e, &self.reduce, &[x, &self.parts, &self.choices]);
        e.dispatch_thread_groups(size(self.width.div_ceil(128), batch), size(128, 1));
    }
}
#[test]
fn pin_hits_before_evicting() {
    let mut c = Cache {
        clock: 1,
        selections: 0,
        uploads: 0,
        slots: vec![(11, 1), (3, 1), (4, 1)],
    };
    let mut batch = [[6, 7], [11, 8], [6, 9]];
    assert_eq!(c.assign(&mut batch), [(1, 6)]);
    assert_eq!(batch, [[1, 7], [0, 8], [1, 9]]);
}
