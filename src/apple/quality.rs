//! Optional checkpoint test. Score the same next token at each step so a
//! greedy tie cannot change the continuation seen by either backend.
use super::*;
use crate::{hub, weights::Precision};
use serde_json::json;
use tokenizers::Tokenizer;

const TEXTS: &[(&str, &str)] = &[
    (
        "fr",
        "À la fin de septembre, nous avons rangé les outils dans la remise. Le jardin avait encore besoin d'eau, mais la vieille pompe ne fonctionnait plus. Mon voisin a retiré le filtre, l'a nettoyé et l'a remis en place. Quelques minutes plus tard, l'eau coulait de nouveau entre les rangées de tomates.",
    ),
    (
        "en",
        "The archivist placed the map on a wide table and turned it so the coast faced the window. Three streets had disappeared from the modern plan of the town. They followed the original curve of the river, which had been diverted in the spring of 1892 to make room for a new railway station.",
    ),
    (
        "python",
        "def merge_intervals(intervals):\n    merged = []\n    for start, end in sorted(intervals):\n        if merged and start <= merged[-1][1]:\n            merged[-1][1] = max(merged[-1][1], end)\n        else:\n            merged.append([start, end])\n    return merged\n\nassert merge_intervals([(5, 6), (1, 3), (2, 4)]) == [[1, 4], [5, 6]]\n",
    ),
    (
        "reasoning",
        "A depot receives 14 boxes each morning for five days. Every box contains 12 identical notebooks. The depot receives 14 × 5 = 70 boxes in total, so it has 70 × 12 = 840 notebooks. If the notebooks are shared equally among seven schools, each school will receive 840 ÷ 7 = 120 notebooks.",
    ),
];

fn load(strict: bool) -> Result<(Apple, Model)> {
    let path = hub::resolve("qwen3")?;
    let mut m = Model::load(&path, Precision::Mixed)?;
    let bytes = 512 * m.c.kv_stride();
    let backend = Apple::new(&mut m, bytes, strict)?;
    ensure!(backend.affine != strict, "unexpected kernel selection");
    Ok((backend, m))
}

fn scores(backend: &Apple, vocab: usize) -> &[f32] {
    // All calls follow synchronous forward. The borrow prevents a new
    // mutable submission until this view of the logits is released.
    unsafe { std::slice::from_raw_parts(backend.logits.contents().cast::<f32>(), vocab) }
}

fn score(backend: &mut Apple, m: &Model, ids: &[u32]) -> Result<(Vec<u32>, f64)> {
    let mut predictions = Vec::new();
    let mut loss = 0.0;
    for (pos, pair) in ids.windows(2).enumerate() {
        let winner = backend.forward(m, &pair[..1], pos, Output::All)?[0];
        predictions.push(winner);
        let z = scores(backend, m.c.vocab);
        let max = z[winner as usize] as f64;
        let sum: f64 = z.iter().map(|&v| (v as f64 - max).exp()).sum();
        loss += sum.ln() + max - z[pair[1] as usize] as f64;
    }
    ensure!(loss.is_finite(), "non-finite cross entropy");
    Ok((predictions, loss))
}

#[test]
#[ignore = "requires Apple Silicon and the local qwen3 preset"]
fn compare_qwen3_distributions() -> Result<()> {
    let path = hub::resolve("qwen3")?;
    let tokenizer = Tokenizer::from_file(path.join("tokenizer.json")).map_err(|e| anyhow!(e))?;
    let (mut reference, old) = load(true)?;
    let (mut candidate, new) = load(false)?;
    let (mut total, mut matches, mut strict_loss, mut fast_loss) = (0, 0, 0., 0.);
    let mut cases = vec![];
    for &(label, text) in TEXTS {
        let tokens = tokenizer.encode(text, false).map_err(|e| anyhow!(e))?;
        let ids = tokens.get_ids();
        ensure!((2..=513).contains(&ids.len()), "unexpected fixture length");
        let (a, x) = score(&mut reference, &old, ids)?;
        let (b, y) = score(&mut candidate, &new, ids)?;
        let same = a.iter().zip(&b).filter(|(u, v)| u == v).count();
        let n = ids.len() - 1;
        cases.push(
            json!({"case":label, "text":text, "positions":n, "same_top1":same,
            "strict_nll_nats": x / n as f64, "metal_nll_nats": y / n as f64}),
        );
        total += n;
        matches += same;
        strict_loss += x;
        fast_loss += y;
    }
    let strict = strict_loss / total as f64;
    let fast = fast_loss / total as f64;
    println!(
        "SILEX_QUALITY {}",
        json!({"model":"qwen3", "version":env!("CARGO_PKG_VERSION"),
        "positions":total, "same_top1": matches, "strict_perplexity": strict.exp(),
        "metal_perplexity": fast.exp(), "delta_nll_nats":fast-strict, "cases": cases})
    );
    // Regression guards for this fixture only. Report the actual deltas, too.
    ensure!(matches * 100 >= 99 * total, "top-1 agreement below 99%");
    ensure!(
        (fast - strict).abs() <= 0.001,
        "mean loss shifted by more than 0.001 nat"
    );
    Ok(())
}

// Replay the first split in a saved classic benchmark. Compare the entire
// next-token distribution only while the prompt and generated history agree.
#[test]
#[ignore = "requires Apple Silicon and the local qwen3 preset"]
fn inspect_workshop_split() -> Result<()> {
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read("benchmarks/v0.3/m5-pro-workshop.json")?)?;
    let prompt: Vec<u32> = serde_json::from_value(report["prompt_ids"].clone())?;
    let results = &report["results"];
    let a: Vec<u32> = serde_json::from_value(results["baseline"]["ids"].clone())?;
    let b: Vec<u32> = serde_json::from_value(results["metal"]["ids"].clone())?;
    let n = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    ensure!(!prompt.is_empty() && n < a.len().min(b.len()) && prompt.len() + n <= 512);
    let replay = |strict, ids: &[u32]| -> Result<Vec<f64>> {
        let (mut backend, m) = load(strict)?;
        ensure!(
            prompt
                .iter()
                .chain(ids)
                .all(|&id| (id as usize) < m.c.vocab)
        );
        let mut pos = 0;
        while prompt.len() - pos > BATCH {
            backend.forward(&m, &prompt[pos..pos + BATCH], pos, Output::CacheOnly)?;
            pos += BATCH;
        }
        let mut winner = backend.forward(&m, &prompt[pos..], pos, Output::Last)?[0];
        for (i, &id) in ids[..n].iter().enumerate() {
            ensure!(winner == id, "replay diverged at {i}");
            winner = backend.forward(&m, &[id], prompt.len() + i, Output::All)?[0];
        }
        ensure!(winner == ids[n], "unexpected winner at {n}");
        let z = scores(&backend, m.c.vocab);
        let max = z[winner as usize] as f64;
        let mut values: Vec<_> = z.iter().map(|&v| (v as f64 - max).exp()).collect();
        let sum: f64 = values.iter().sum();
        ensure!(sum.is_finite());
        for v in &mut values {
            *v /= sum;
        }
        Ok(values)
    };
    let strict = replay(true, &a)?;
    let fast = replay(false, &b)?;
    let tv = 0.5
        * strict
            .iter()
            .zip(&fast)
            .map(|(x, y)| (x - y).abs())
            .sum::<f64>();
    let top = |p: &[f64]| {
        let mut indices: Vec<_> = (0..p.len()).collect();
        indices.select_nth_unstable_by(3, |&i, &j| p[j].total_cmp(&p[i]));
        indices[..3].sort_unstable_by(|&i, &j| p[j].total_cmp(&p[i]));
        indices[..3]
            .iter()
            .map(|&i| json!({"id":i,"probability":p[i]}))
            .collect::<Vec<_>>()
    };
    println!(
        "SILEX_DIAGNOSTIC {}",
        json!({"model":"qwen3","case":"workshop",
        "common_prefix_tokens":n, "total_variation":tv,
        "strict_top3":top(&strict),"metal_top3":top(&fast)})
    );
    Ok(())
}
