#!/usr/bin/env python3
"""Write a random Q4 checkpoint with the tensor shapes of a real Qwen3 model.

The text it generates is meaningless. It exists to measure speed and compare
token IDs between builds without downloading a model.
"""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

SHAPES = {
    # width, feed-forward, query heads, key/value heads, layers
    "4b": (2560, 9728, 32, 8, 36),
    "8b": (4096, 12288, 32, 8, 36),
}
HEAD = 128
VOCAB = 151936
WORDS = 4096


def matrices(shape, depth):
    width, ff, heads, kv, layers = SHAPES[shape]
    yield "model.embed_tokens", VOCAB, width
    for i in range(depth or layers):
        attention = f"model.layers.{i}.self_attn"
        yield f"{attention}.q_proj", heads * HEAD, width
        yield f"{attention}.k_proj", kv * HEAD, width
        yield f"{attention}.v_proj", kv * HEAD, width
        yield f"{attention}.o_proj", width, heads * HEAD
        yield f"model.layers.{i}.mlp.gate_proj", ff, width
        yield f"model.layers.{i}.mlp.up_proj", ff, width
        yield f"model.layers.{i}.mlp.down_proj", width, ff


def vectors(shape, depth):
    width, *_, layers = SHAPES[shape]
    yield "model.norm", width
    for i in range(depth or layers):
        yield f"model.layers.{i}.input_layernorm", width
        yield f"model.layers.{i}.post_attention_layernorm", width
        yield f"model.layers.{i}.self_attn.q_norm", HEAD
        yield f"model.layers.{i}.self_attn.k_norm", HEAD


def write(folder, shape, depth=None, seed=7):
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    width, ff, heads, kv, layers = SHAPES[shape]
    config = {
        "model_type": "qwen3",
        "hidden_size": width,
        "intermediate_size": ff,
        "num_attention_heads": heads,
        "num_key_value_heads": kv,
        "head_dim": HEAD,
        "num_hidden_layers": depth or layers,
        "vocab_size": VOCAB,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
        "hidden_act": "silu",
        "quantization": {"group_size": 64, "bits": 4},
    }
    (folder / "config.json").write_text(json.dumps(config))
    words = {f"w{i}": i for i in range(WORDS)} | {"<unk>": WORDS}
    tokenizer = {
        "version": "1.0",
        "added_tokens": [],
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "model": {"type": "WordLevel", "vocab": words, "unk_token": "<unk>"},
    }
    (folder / "tokenizer.json").write_text(json.dumps(tokenizer))

    header, offset = {}, 0

    def declare(name, dtype, dims, size):
        nonlocal offset
        header[name] = {
            "dtype": dtype,
            "shape": dims,
            "data_offsets": [offset, offset + size],
        }
        offset += size

    for name, rows, cols in matrices(shape, depth):
        declare(f"{name}.weight", "U32", [rows, cols // 8], rows * cols // 2)
        declare(f"{name}.scales", "F16", [rows, cols // 64], rows * cols // 32)
        declare(f"{name}.biases", "F16", [rows, cols // 64], rows * cols // 32)
    for name, size in vectors(shape, depth):
        declare(f"{name}.weight", "F16", [size], 2 * size)
    text = json.dumps(header).encode()
    text += b" " * (-len(text) % 8)
    with (folder / "model.safetensors").open("wb") as out:
        out.write(struct.pack("<Q", len(text)))
        out.write(text)
        for _, rows, cols in matrices(shape, depth):
            out.write(rng.bytes(rows * cols // 2))
            # Unit-variance rows keep activations finite through every layer.
            sign = np.where(rng.random((rows, cols // 64)) < 0.5, -1, 1)
            step = rng.uniform(0.5, 1.5, sign.shape) * sign / (4.6 * cols**0.5)
            step = step.astype(np.float16)
            out.write(step.tobytes())
            out.write((step.astype(np.float32) * -7.5).astype(np.float16).tobytes())
        for _, size in vectors(shape, depth):
            out.write(rng.uniform(0.8, 1.2, size).astype(np.float16).tobytes())
    return offset


def prompt(count):
    """The word and token ID sequences are identical by construction."""
    ids = [(i * 37 + 11) % WORDS for i in range(count)]
    return " ".join(f"w{i}" for i in ids), ids


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--shape", choices=SHAPES, default="4b")
    args.add_argument("--layers", type=int)
    args = args.parse_args()
    size = write(args.folder, args.shape, args.layers)
    print(f"{args.folder}: {size / 2**30:.2f} GiB of random weights")
