//! Bit-exact and FP64 checks on small random models. No download needed.
use super::*;
use crate::model::{Config, Layer};

#[test]
fn metal_projection_variants_match_unpacked_f32() -> Result<()> {
    check_projections::<128>()?;
    check_projections::<2560>()
}

fn check_projections<const WIDTH: usize>() -> Result<()> {
    let Some(device) = Device::system_default() else {
        return Ok(());
    };
    let c = serde_json::from_value(serde_json::json!({
        "model_type":"llama","hidden_size":WIDTH,"intermediate_size":WIDTH,"head_dim":64,
        "num_attention_heads":2,"num_key_value_heads":1,"num_hidden_layers":1,
        "vocab_size":64,"max_position_embeddings":64,"rms_norm_eps":0.00001,"hidden_act":"silu"
    }))?;
    let matrices = [4usize, 8].map(|bits| {
        let mut words = vec![];
        for g in 0..WIDTH as u32 {
            let sign = if g % 3 == 0 { -1.0 } else { 1.0 };
            let scale = half::f16::from_f32(sign / ((1u32 << bits) - 1) as f32).to_bits();
            words.push(
                u32::from(scale) | (u32::from(half::f16::from_f32(-0.5 * sign).to_bits()) << 16),
            );
            for idx in 0..2 * bits {
                words.push((g * 137 + idx as u32).wrapping_mul(2654435761));
            }
        }
        Matrix {
            rows: 64,
            cols: WIDTH,
            bits,
            words,
        }
    });
    let mut m = Model {
        c,
        sources: vec![],
        matrices: matrices.to_vec(),
        layers: vec![],
        vectors: vec![],
        embed: 0,
        output: 0,
        norm: 0,
        fingerprint: blake3::hash(b"test"),
        report: vec![],
    };
    let backend = Apple::new(&mut m, 4096, false)?;
    let x = (0..BATCH * WIDTH)
        .map(|i| ((i * 71 % 199) as f32 - 99.0) / 100.0)
        .collect::<Vec<_>>();
    let input = device.new_buffer_with_data(
        x.as_ptr().cast(),
        std::mem::size_of_val(x.as_slice()) as _,
        STORAGE,
    );
    for (id, matrix) in matrices.iter().enumerate() {
        let rows = (0..64).map(|i| matrix.unpack(i)).collect::<Vec<_>>();
        for (p, tile) in [1, 4, 32, 2].into_iter().enumerate() {
            if tile == 2 && !(backend.affine && matrix.bits == 4) {
                continue;
            }
            if tile == 32 && !backend.tiled {
                continue;
            }
            autoreleasepool(|| -> Result<()> {
                let cmd = backend.queue.new_command_buffer();
                let e = cmd.new_compute_command_encoder();
                bind(
                    e,
                    &backend.projections[id][p],
                    &[&backend.weights[id], &input, &backend.logits, &input],
                );
                bytes(e, 4, &[64, 0, 0, BATCH as u32]);
                let single_q4 = matrix.bits == 4 && tile == 1;
                let group_rows = if single_q4 {
                    DECODE_GROUPS * decode_rows(m.c.width)
                } else if tile == 32 {
                    32
                } else if matrix.bits == 4 {
                    8
                } else {
                    4
                };
                e.dispatch_thread_groups(
                    size(64 / group_rows, if single_q4 { 1 } else { BATCH / tile }),
                    size(if single_q4 { DECODE_GROUPS * 32 } else { 128 }, 1),
                );
                e.end_encoding();
                cmd.commit();
                cmd.wait_until_completed();
                ensure!(
                    cmd.status() == MTLCommandBufferStatus::Completed,
                    "projection test failed"
                );
                let count = if single_q4 { 1 } else { BATCH };
                // The command has finished writing 64 rows per active token.
                let out = unsafe {
                    std::slice::from_raw_parts(backend.logits.contents().cast::<f32>(), 64 * count)
                };
                for (token, activation) in x.as_chunks::<WIDTH>().0.iter().take(count).enumerate() {
                    for (row, w) in rows.iter().enumerate() {
                        let want: f64 = w
                            .iter()
                            .zip(activation)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        let got = f64::from(out[token * 64 + row]);
                        assert!(
                            (want - got).abs() < 0.0001,
                            "Q{} tile {tile}, token {token}, row {row}: {got} vs {want}",
                            matrix.bits
                        );
                    }
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

// Each position of a causal batch must match the corresponding decode
// step, including when the singleton uses fused QKV and SwiGLU.
#[test]
fn fused_decode_matches_batched_logits_and_kv_bit_for_bit() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    // Qwen2 biases, Qwen3 head norms, mixed fallback and an odd vocabulary.
    // 320 and 576 exercise tail words in the SIMD loop.
    for (width, vocab, bias, mixed, strict) in [
        (320, 68, true, false, false),
        (2048, 68, false, false, false),
        (2048, 72, false, false, true),
        (2048, 72, true, true, false),
        (320, 67, false, true, false),
    ] {
        let mut m = tiny(width, 64, vocab, bias, mixed)?;
        let stride = m.c.kv_stride();
        let mut backend = Apple::new(&mut m, PREFILL * stride, strict)?;
        assert_eq!(backend.affine, width == 2048 && !strict);
        if !mixed {
            let page: Vec<_> = (0..PREFILL).map(|pos| (pos % vocab) as u32).collect();
            backend.forward(&m, &page, 0, Output::CacheOnly)?;
            let wide = backend.kv().to_vec();
            backend.kv().fill(0);
            for (i, ids) in page.chunks(BATCH).enumerate() {
                backend.forward(&m, ids, i * BATCH, Output::CacheOnly)?;
            }
            assert_eq!(
                backend.kv(),
                wide,
                "64 positions must match two 32-position pages"
            );
            backend.kv().fill(0);
        }
        let logits = |b: &Apple, count: usize| {
            // Both command buffers complete before the shared logits are read.
            unsafe {
                std::slice::from_raw_parts(b.logits.contents().cast::<u32>(), count * vocab)
                    .to_vec()
            }
        };
        let ids = [3, 11, 23, 1];
        let batched = backend.forward(&m, &ids, 0, Output::All)?;
        let expected = logits(&backend, 4);
        let kv = backend.kv().to_vec();
        backend.kv().fill(0);
        backend.forward(&m, &ids[..3], 0, Output::All)?;
        assert_eq!(logits(&backend, 3), &expected[..3 * vocab]);
        assert_eq!(&backend.kv()[..3 * stride], &kv[..3 * stride]);
        backend.kv().fill(0);
        for (pos, id) in ids.iter().enumerate() {
            let token = backend.forward(&m, &[*id], pos, Output::All)?;
            assert_eq!(
                logits(&backend, 1),
                &expected[pos * vocab..(pos + 1) * vocab]
            );
            assert_eq!(token[0], batched[pos]);
        }
        assert_eq!(backend.kv(), kv);

        // Prompt tails must agree after a cache hit, even when only
        // one token is left to evaluate.
        backend.kv().fill(0);
        backend.forward(&m, &ids, 0, Output::Last)?;
        let expected_last = logits(&backend, 1);
        let prompt_kv = backend.kv().to_vec();
        backend.kv().fill(0);
        backend.forward(&m, &ids[..3], 0, Output::Last)?;
        backend.forward(&m, &ids[3..], 3, Output::Last)?;
        assert_eq!(logits(&backend, 1), expected_last);
        assert_eq!(backend.kv(), prompt_kv);

        // Chain real greedy decisions and compare the resulting KV with
        // four synchronous calls. Interrupt the queue before reusing it.
        let mut reference = Vec::new();
        let mut id = ids[0];
        for i in 0..4 {
            id = backend.forward(&m, &[id], i, Output::All)?[0];
            reference.push(id);
        }
        let expected_kv = backend.kv().to_vec();
        assert!(
            backend
                .greedy(&m, ids[0], 0, 4, &mut |_| anyhow::bail!("cancelled"))
                .is_err()
        );
        assert_eq!(backend.greedy(&m, ids[0], 0, 4, &mut |_| Ok(false))?, 2);
        backend.kv().fill(0);
        let mut actual = vec![];
        let submitted = backend.greedy(&m, ids[0], 0, 4, &mut |id| {
            actual.push(id);
            Ok(true)
        })?;
        assert_eq!(submitted, 4);
        assert_eq!(actual, reference);
        assert_eq!(backend.kv(), expected_kv);
    }
    Ok(())
}

/// One random Q4 layer. A mixed model adds Q8 matrices.
fn tiny(width: usize, dim: usize, vocab: usize, bias: bool, mixed: bool) -> Result<Model> {
    let c: Config = serde_json::from_value(serde_json::json!({
        "model_type": if bias {"qwen2"} else {"qwen3"},
        "hidden_size":width,"intermediate_size":576,"head_dim":dim,
        "num_attention_heads":6,"num_key_value_heads":2,"num_hidden_layers":1,
        "vocab_size":vocab,"max_position_embeddings":256,"rms_norm_eps":0.00001,"hidden_act":"silu"
    }))?;
    let mut matrices = vec![];
    let mut add = |rows: usize, cols: usize, bits: usize| {
        let id = matrices.len();
        let mut words = vec![];
        for g in 0..rows * cols / 64 {
            let step = (1. + (g % 13) as f32 / 16.) / ((1 << bits) as f32 * 16.);
            let scale = if g % 2 == 0 { step } else { -step };
            let offset = -scale * ((1 << bits) as f32 / 2.);
            words.push(
                u32::from(half::f16::from_f32(scale).to_bits())
                    | (u32::from(half::f16::from_f32(offset).to_bits()) << 16),
            );
            for i in 0..2 * bits {
                words.push(((g * 17 + i + id * 57) as u32).wrapping_mul(2654435761));
            }
        }
        matrices.push(Matrix {
            rows,
            cols,
            bits,
            words,
        });
        id
    };
    let alt = if mixed { 8 } else { 4 };
    let embed = add(vocab, width, 4);
    let layer = Layer {
        norm: 0,
        post: 0,
        qkv: [
            add(c.q(), width, 4),
            add(c.k(), width, alt),
            add(c.k(), width, 4),
        ],
        biases: bias.then_some([1, 2, 3]),
        qk_norm: (!bias).then_some([4, 5]),
        o: add(width, c.q(), 4),
        mlp: Mlp::Dense([
            add(c.ff, width, 4),
            add(c.ff, width, alt),
            add(width, c.ff, 4),
        ]),
    };
    let vectors = vec![
        vec![1.; width],
        vec![0.1; c.q()],
        vec![-0.2; c.k()],
        vec![0.3; c.k()],
        vec![1.1; dim],
        vec![0.9; dim],
    ];
    Ok(Model {
        c,
        sources: vec![],
        matrices,
        layers: vec![layer],
        vectors,
        embed,
        output: embed,
        norm: 0,
        fingerprint: blake3::hash(b"test"),
        report: vec![],
    })
}

/// Prompt kernels, from the newest GPU to the plainest. A newer GPU must also
/// run the older ones, or a regression would only show on other people's Macs.
const PATHS: [&str; 3] = ["neural", "simd", "basic"];
/// Returns false when this GPU cannot run the requested kernels.
fn force(b: &mut Apple, path: &str) -> bool {
    if path != "neural" {
        b.neural = None;
    }
    if path == "basic" {
        b.tiled = false;
    }
    b.prompt_kernel() == path
}

/// Queued pages, page boundaries and tile sizes must not change one KV byte.
#[test]
fn queued_prompt_pages_match_single_pages_bit_for_bit() -> Result<()> {
    let Some(device) = Device::system_default() else {
        return Ok(());
    };
    let mut tested = 0;
    for (strict, path) in PATHS
        .map(|path| (false, path))
        .into_iter()
        .chain([(true, "simd"), (true, "basic")])
    {
        let mut m = tiny(2048, 64, 72, false, false)?;
        let stride = m.c.kv_stride();
        let mut backend = Apple::new(&mut m, 256 * stride, strict)?;
        // A compile error must not pass as a silent fallback.
        assert_eq!(
            backend.neural.is_some(),
            !strict && neural::supported(&device)
        );
        assert_eq!(backend.tiled, device.supports_family(MTLGPUFamily::Apple7));
        if !force(&mut backend, path) {
            continue;
        }
        tested += 1;
        for count in [1, 16, 17, 33, 64, 65, 135, 200] {
            let ids: Vec<u32> = (0..count).map(|i| (i * 7 % 72) as u32).collect();
            backend.kv().fill(0);
            let mut pages = 0;
            let token = backend.prefill(&m, &ids, 0, &mut || {
                pages += 1;
                true
            })?;
            let kv = backend.kv().to_vec();
            backend.kv().fill(0);
            let mut expected = 0;
            for (i, page) in ids.chunks(BATCH).enumerate() {
                let last = i == (count - 1) / BATCH;
                let output = if last {
                    Output::Last
                } else {
                    Output::CacheOnly
                };
                let winner = backend.forward(&m, page, i * BATCH, output)?;
                expected = winner.first().copied().unwrap_or_default();
            }
            assert_eq!(token, expected, "{count} tokens");
            assert!(
                backend.kv() == kv,
                "KV differs for {count} tokens, {path}, strict {strict}"
            );
            // Resume after a prefix hit, then cancel with pages in flight.
            // The SIMD tiles round full pages and tails differently, so
            // only a page boundary gives them the same bytes.
            for start in [BATCH, 45, 77] {
                if count <= start || (path == "simd" && start != BATCH) {
                    continue;
                }
                let rest = backend.prefill(&m, &ids[start..], start, &mut || true)?;
                assert_eq!(rest, expected);
                assert!(
                    backend.kv() == kv,
                    "KV differs for {count} tokens resumed at {start}, {path}, strict {strict}"
                );
            }
            if pages > 0 {
                assert!(backend.prefill(&m, &ids, 0, &mut || false).is_err());
                assert_eq!(backend.prefill(&m, &ids, 0, &mut || true)?, expected);
            }
        }
    }
    assert!(tested >= 2, "the basic kernels run everywhere");
    Ok(())
}

/// Every store mode is covered: plain, bias, residual and SwiGLU.
#[test]
fn prompt_kernels_match_strict_f32() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    for (width, dim, count, bias, mixed) in [
        (320, 64, 45, true, false),
        (2048, 128, 150, false, false),
        (2048, 64, 150, true, true),
    ] {
        let ids: Vec<u32> = (0..count).map(|i| (i * 11 % 72) as u32).collect();
        // The basic kernels only use plain FP32 sums and serve as reference.
        let run = |strict: bool, path: &str| -> Result<Option<(Vec<f32>, Vec<u8>)>> {
            let mut m = tiny(width, dim, 72, bias, mixed)?;
            let bytes = count * m.c.kv_stride();
            let mut backend = Apple::new(&mut m, bytes, strict)?;
            if !force(&mut backend, path) {
                return Ok(None);
            }
            backend.prefill(&m, &ids, 0, &mut || true)?;
            Ok(Some((backend.logits(72).to_vec(), backend.kv().to_vec())))
        };
        let (want, reference) = run(true, "basic")?.unwrap();
        for path in PATHS {
            let Some((got, kv)) = run(false, path)? else {
                continue;
            };
            // FP32 rounding can move an INT8 value across a boundary, by one step.
            let mut moved = 0;
            for (a, b) in reference.chunks(dim + 4).zip(kv.chunks(dim + 4)) {
                for (&x, &y) in a[4..].iter().zip(&b[4..]) {
                    let step = (x as i8).abs_diff(y as i8);
                    assert!(step <= 1, "width {width}, {path}: KV moved by {step}");
                    moved += usize::from(step);
                }
            }
            assert!(
                moved * 1000 <= kv.len(),
                "{moved} of {} KV values",
                kv.len()
            );
            let peak = |v: &[f32]| v.iter().fold(0f32, |m, v| m.max(v.abs()));
            let delta: Vec<f32> = want.iter().zip(&got).map(|(a, b)| a - b).collect();
            let error = peak(&delta) / peak(&want);
            // Without a moved value, only FP32 rounding remains.
            let limit = if moved == 0 { 2e-5 } else { 1e-3 };
            assert!(
                error < limit,
                "width {width}, {path}: relative error {error}"
            );
        }
    }
    Ok(())
}
