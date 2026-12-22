//! Offline end-to-end fixture. Two tiny Qwen3 layers, no downloaded files.
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::Path, process::Command};

fn checkpoint(root: &Path, moe: bool, answer: usize) {
    let config = json!({
        "model_type":if moe{"qwen3_moe"}else{"qwen3"},"hidden_size":64,
        "intermediate_size":64,"num_attention_heads":1,"num_key_value_heads":1,
        "num_hidden_layers":2,"vocab_size":4,"rms_norm_eps":0.00001,
        "max_position_embeddings":256,"hidden_act":"silu",
        "num_experts":if moe{3}else{0},"num_experts_per_tok":2,
        "moe_intermediate_size":64,"norm_topk_prob":true
    });
    let tok = json!({"version":"1.0","added_tokens":[],
        "pre_tokenizer":{"type":"Whitespace"},
        "model":{"type":"WordLevel","vocab":{"hello":0,"yes":1,"no":2,"other":3},"unk_token":"other"}});
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("config.json"), config.to_string()).unwrap();
    fs::write(root.join("tokenizer.json"), tok.to_string()).unwrap();
    let mut data = BTreeMap::new();
    data.insert(
        "model.embed_tokens.weight".to_string(),
        (vec![4, 64], vec![0.25f32; 256]),
    );
    let mut logits = vec![0.; 256];
    logits[64 * answer..64 * (answer + 1)].fill(1.);
    data.insert("lm_head.weight".into(), (vec![4, 64], logits));
    data.insert("model.norm.weight".into(), (vec![64], vec![1.; 64]));
    for i in 0..2 {
        let prefix = format!("model.layers.{i}");
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ] {
            data.insert(format!("{prefix}.{name}.weight"), (vec![64], vec![1.; 64]));
        }
        for name in ["q", "k", "v", "o"] {
            data.insert(
                format!("{prefix}.self_attn.{name}_proj.weight"),
                (vec![64, 64], vec![0.002; 4096]),
            );
        }
        if moe {
            data.insert(
                format!("{prefix}.mlp.gate.weight"),
                (
                    vec![3, 64],
                    (0..192).map(|k| (k / 64) as f32 * 0.0001).collect(),
                ),
            );
        }
        for expert in 0..if moe { 3 } else { 1 } {
            let suffix = if moe {
                format!(".experts.{expert}")
            } else {
                String::new()
            };
            for name in ["gate", "up", "down"] {
                data.insert(
                    format!("{prefix}.mlp{suffix}.{name}_proj.weight"),
                    (vec![64, 64], vec![(expert + 1) as f32 * 0.001; 4096]),
                );
            }
        }
    }
    let views = data.iter().map(|(name, (shape, buf))| {
        (
            name,
            TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(buf)).unwrap(),
        )
    });
    serialize_to_file(views, None, &root.join("model.safetensors")).unwrap();
}

fn run(folder: &Path, flags: &[&str]) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_silex"))
        .env("SILEX_HOME", folder.join("cache"))
        .arg("--model")
        .arg(folder)
        .args([
            "--backend",
            "cpu",
            "run",
            "--max-tokens",
            "11",
            "--json",
            "--raw",
        ])
        .args(flags)
        .arg("hello ".repeat(35))
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[test]
fn rejection_overwrites_uncommitted_kv() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path();
    checkpoint(path, false, 1);
    let plain = run(path, &["--speculate", "0"]);
    let draft = path.join("draft");
    checkpoint(&draft, false, 2);
    let rejected = run(path, &["--draft", draft.to_str().unwrap()]);
    assert_eq!(rejected["ids"], plain["ids"]);
    assert_eq!(rejected["metrics"]["accepted"], 0);
    assert!(rejected["metrics"]["proposed"].as_u64().unwrap() > 0);
    assert_eq!(rejected["metrics"]["cache"]["disk"], 34);
    let accepted = run(path, &["--draft", path.to_str().unwrap()]);
    assert_eq!(plain["ids"], accepted["ids"]);
    assert!(accepted["metrics"]["accepted"].as_u64().unwrap() > 0);
    assert!(accepted["metrics"]["decode_passes"].as_u64().unwrap() < 10);
}

#[test]
fn routed_experts_and_lookup_are_deterministic() {
    let tmp = tempfile::tempdir().unwrap();
    checkpoint(tmp.path(), true, 1);
    let plain = run(tmp.path(), &["--speculate", "0"]);
    let speculative = run(tmp.path(), &["--speculate", "4"]);
    assert_eq!(speculative["ids"], json!([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]));
    assert_eq!(plain["ids"], speculative["ids"]);
    assert!(speculative["metrics"]["accepted"].as_u64().unwrap() > 0);
}
