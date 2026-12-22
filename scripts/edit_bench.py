#!/usr/bin/env python3
"""Measure a small code edit with repeated spans, separately from free-form writing."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", default="target/release/silex", type=Path)
parser.add_argument("--model", default="qwen3")
parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--mlx", action="store_true")
args = parser.parse_args()
before = """def rolling_average(samples, width):
    if width <= 0:
        raise ValueError("width must be positive")
    result = []
    total = 0.0
    for index, value in enumerate(samples):
        total += value
        if index >= width:
            total -= samples[index - width]
        if index + 1 >= width:
            result.append(total / width)
    return result"""
prompt = (
    "Rename rolling_average to moving_average. Keep the rest of the Python code "
    "exactly as is. Return just the complete function in a Python code block.\n\n"
    "```python\n" + before + "\n```"
)
out = {
    "prompt": prompt,
    "model": args.model,
    "warmup": 1,
    "samples": args.runs,
    "series": {},
}
for k in [0, 4]:
    command = [
        args.binary,
        "--model",
        args.model,
        "--speculate",
        str(k),
        "bench",
        prompt,
        "--runs",
        str(args.runs),
        "--max-tokens",
        "160",
    ]
    records = list(
        map(json.loads, subprocess.check_output(command, text=True).splitlines())
    )
    metrics = [r["metrics"] for r in records]
    assert all(r["ids"] == records[0]["ids"] for r in records)
    out["series"][str(k)] = {
        "engine": records[0]["engine"],
        "ids": records[0]["ids"],
        "metrics": metrics,
        "median": {
            key: statistics.median(m[key] for m in metrics)
            for key in ["ttft_ms", "decode_tps", "total_ms"]
        },
    }
out["same_ids"] = out["series"]["0"]["ids"] == out["series"]["4"]["ids"]
if args.mlx:
    from mlx_reference import measure

    folder = (
        Path(os.environ.get("SILEX_HOME", Path.home() / "Library/Caches/silex"))
        / "models"
        / args.model
    )
    out["os"] = platform.platform()
    out["hardware"] = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    with (folder / "model.safetensors").open("rb") as f:
        out["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    formatted = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n"
    )
    count = out["series"]["0"]["metrics"][0]["prompt_tokens"]
    records = measure(folder, formatted, count, args.runs, 160, out)
    assert all(r["ids"] == records[0]["ids"] for r in records)
    metrics = [r["metrics"] for r in records]
    out["series"]["mlx_lm"] = {
        "ids": records[0]["ids"],
        "metrics": metrics,
        "median": {
            key: statistics.median(m[key] for m in metrics)
            for key in ["ttft_ms", "decode_tps", "total_ms"]
        },
    }
    out["mlx_same_ids"] = records[0]["ids"] == out["series"]["0"]["ids"]
print(json.dumps(out, indent=2))
if not out["same_ids"]:
    raise SystemExit("greedy IDs diverged")
