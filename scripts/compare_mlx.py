#!/usr/bin/env python3
"""Compare warm models, batch one. All series use the same local checkpoint."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
from pathlib import Path

PROMPT = (
    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
    "<|im_start|>user\nDescribe in detail how a rainbow forms and why the colors "
    "always appear in the same order. Use at least 200 words.<|im_end|>\n"
    "<|im_start|>assistant\n"
)
ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", type=Path, default=ROOT / "target/release/silex")
parser.add_argument("--model", default="qwen", choices=["qwen", "qwen3"])
parser.add_argument("--runs", type=int, default=5)
parser.add_argument("--tokens", type=int, default=96)
parser.add_argument("--no-mlx", action="store_true")
args = parser.parse_args()
home = Path(os.environ.get("SILEX_HOME", Path.home() / "Library/Caches/silex"))
folder = (home / "models" / args.model).resolve()
if not (folder / "model.safetensors").exists():
    parser.error(f"Run silex pull {args.model} first (or set SILEX_HOME)")
if args.runs < 1 or args.tokens < 2:
    parser.error("Use positive runs and at least two generated tokens")
report = {
    "os": platform.platform(),
    "model": folder.name,
    "prompt": PROMPT,
    "cap": args.tokens,
    "warmup": 1,
    "runs": args.runs,
    "results": {},
}
if platform.system() == "Darwin":
    report["hardware"] = subprocess.check_output(
        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    report["ram_gib"] = (
        int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])) // 2**30
    )
with (folder / "model.safetensors").open("rb") as f:
    report["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()


def record(key, rows):
    ids = rows[0]["ids"]
    assert all(r["ids"] == ids for r in rows), "unstable greedy outputs"
    stats = [r["metrics"] for r in rows]
    report["results"][key] = {
        "median": {
            k: statistics.median(s[k] for s in stats)
            for k in ("ttft_ms", "decode_tps", "total_ms")
        },
        "samples": stats,
        "ids": ids,
    }


for tag, flags in [
    ("metal", ["--speculate", "0"]),
    ("metal_lookup", ["--speculate", "4"]),
    ("metal_ram", ["--speculate", "0", "--reuse", "--disk-mib", "0"]),
    ("metal_disk", ["--speculate", "0", "--reuse", "--ram-mib", "0"]),
]:
    with tempfile.TemporaryDirectory() as work:
        cmd = [
            args.binary,
            "bench",
            PROMPT,
            "--raw",
            "--backend",
            "metal",
            "--model",
            folder,
            "--max-tokens",
            str(args.tokens),
            "--runs",
            str(args.runs),
            *flags,
        ]
        lines = subprocess.check_output(
            cmd, text=True, env=dict(os.environ, SILEX_HOME=work)
        )
        rows = [json.loads(line) for line in lines.splitlines()]
        record(tag, rows)
        report["silex"] = rows[0]["engine"]["version"]
        if report["results"][tag]["ids"] != report["results"]["metal"]["ids"]:
            raise RuntimeError(f"Different tokens in {tag}")

if not args.no_mlx:
    from mlx_reference import measure

    count = report["results"]["metal"]["samples"][0]["prompt_tokens"]
    record("mlx_lm", measure(folder, PROMPT, count, args.runs, args.tokens, report))
    a, b = [report["results"][key]["ids"] for key in ("metal", "mlx_lm")]
    report["common_prefix_tokens"] = next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )
print(json.dumps(report, indent=2))
