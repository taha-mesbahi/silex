//! Small random-free checkpoints written on the spot. No download needed.
use safetensors::{
    Dtype,
    tensor::{TensorView, serialize_to_file},
};
use serde_json::json;
use std::{collections::BTreeMap, fs, path::Path};

pub fn checkpoint(root: &Path, moe: bool, answer: usize) {
    fixture(root, moe, answer, false);
}
pub fn fixture(root: &Path, moe: bool, answer: usize, sharded: bool) {
    let (depth, ff) = if sharded { (12, 1024) } else { (2, 64) };
    let config = json!({
        "model_type":if moe{"qwen3_moe"}else{"qwen3"},"hidden_size":64,
        "intermediate_size":ff,"num_attention_heads":1,"num_key_value_heads":1,
        "num_hidden_layers":depth,"vocab_size":4,"rms_norm_eps":0.00001,
        "max_position_embeddings":256,"hidden_act":"silu",
        "num_experts":if moe{3}else{0},"num_experts_per_tok":2,
        "moe_intermediate_size":ff,"norm_topk_prob":true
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
    for i in 0..depth {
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
        for name in ["gate", "up", "down"] {
            let shape = if name == "down" {
                vec![64, ff]
            } else {
                vec![ff, 64]
            };
            let matrix = |expert| vec![(expert + 1) as f32 * 0.001; ff * 64];
            if moe && sharded {
                let mut stacked = shape;
                stacked.insert(0, 3);
                data.insert(
                    format!("{prefix}.mlp.switch_mlp.{name}_proj.weight"),
                    (stacked, (0..3).flat_map(matrix).collect()),
                );
            } else {
                for expert in 0..if moe { 3 } else { 1 } {
                    let suffix = if moe {
                        format!(".experts.{expert}")
                    } else {
                        String::new()
                    };
                    data.insert(
                        format!("{prefix}.mlp{suffix}.{name}_proj.weight"),
                        (shape.clone(), matrix(expert)),
                    );
                }
            }
        }
    }
    let views = data.iter().map(|(name, (shape, buf))| {
        (
            name,
            TensorView::new(Dtype::F32, shape.clone(), bytemuck::cast_slice(buf)).unwrap(),
        )
    });
    if sharded {
        let (left, right): (Vec<_>, Vec<_>) = views.partition(|(name, _)| name.contains(".mlp."));
        serialize_to_file(left, None, &root.join("model-1.safetensors")).unwrap();
        serialize_to_file(right, None, &root.join("model-2.safetensors")).unwrap();
    } else {
        serialize_to_file(views, None, &root.join("model.safetensors")).unwrap();
    }
}
