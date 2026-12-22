#!/usr/bin/env python3
"""Interleave Silex builds and MLX-LM on one synthetic checkpoint.

Each round starts every engine once, so background load affects all of them.
Report the median and the best sample. A large gap means a busy machine.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from classic_bench import digest, power
from synthetic import prompt

WARMUP = 1


def silex(binary, backend, folder, count, cap, runs, home):
    text, _ = prompt(count)
    command = [binary, "--model", folder, "--backend", backend, "--context", 2048]
    command += ["--speculate", 0, "--ram-mib", 0, "--disk-mib", 0]
    command += ["bench", text, "--raw", "--max-tokens", cap, "--runs", runs]
    out = subprocess.run(
        [str(v) for v in command],
        env={**os.environ, "SILEX_HOME": home},
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    rows = [json.loads(line) for line in out.splitlines()]
    return {
        "kernel": rows[0]["engine"].get("prompt_kernel", "simd"),
        "ids": rows[0]["ids"],
        "samples": [
            [r["metrics"]["ttft_ms"], r["metrics"]["decode_tps"]] for r in rows
        ],
    }


def mlx(folder, count, cap, runs):
    # A child process releases the MLX heap before the next engine starts.
    command = [sys.executable, __file__, folder, "--mlx-child", count, cap, runs]
    out = subprocess.run(
        [str(v) for v in command], check=True, capture_output=True, text=True
    ).stdout
    return json.loads(out)


def mlx_child(folder, count, cap, runs):
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.utils import load_model

    model, _ = load_model(folder)
    _, ids = prompt(count)
    samples = []
    for i in range(WARMUP + runs):
        mx.synchronize()
        start, first, output = perf_counter(), None, []
        for token, _ in generate_step(mx.array(ids), model, max_tokens=cap):
            output.append(int(token))
            now = perf_counter()
            first = first or now
        if i >= WARMUP:
            samples.append([1000 * (first - start), (cap - 1) / (now - first)])
    print(json.dumps({"kernel": "mlx", "ids": output, "samples": samples}))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("folder", type=Path)
    args.add_argument("--build", action="append", default=[], metavar="NAME=PATH")
    args.add_argument("--prompts", type=int, nargs="+", default=[32, 128, 512])
    args.add_argument("--rounds", type=int, default=3)
    args.add_argument("--runs", type=int, default=2)
    args.add_argument("--tokens", type=int, default=16)
    args.add_argument("--mlx", action="store_true")
    args.add_argument("--output", type=Path)
    args.add_argument("--mlx-child", type=int, nargs=3, help=argparse.SUPPRESS)
    args = args.parse_args()
    if args.mlx_child:
        return mlx_child(args.folder, *args.mlx_child)

    builds = dict(entry.split("=", 1) for entry in args.build)
    report = {
        "checkpoint": "synthetic random weights, see scripts/synthetic.py",
        "config": json.loads((args.folder / "config.json").read_text()),
        "power": power(),
        "load_before": os.getloadavg()[0],
        "builds": {name: digest(Path(path)) for name, path in builds.items()},
        "cases": [],
    }
    with tempfile.TemporaryDirectory() as home:
        for count in args.prompts:
            found = {}
            for _ in range(args.rounds):
                for name, path in builds.items():
                    row = silex(
                        path, "metal", args.folder, count, args.tokens, args.runs, home
                    )
                    found.setdefault(name, []).append(row)
                if args.mlx:
                    row = mlx(args.folder, count, args.tokens, args.runs)
                    found.setdefault("mlx-lm", []).append(row)
            case = {"prompt_tokens": count, "engines": {}}
            for name, rows in found.items():
                ttft, rate = zip(*(s for r in rows for s in r["samples"]))
                case["engines"][name] = {
                    "kernel": rows[0]["kernel"],
                    "ttft_ms": [round(v, 2) for v in ttft],
                    "decode_tps": [round(v, 2) for v in rate],
                    "ids": rows[0]["ids"],
                    "stable_ids": all(r["ids"] == rows[0]["ids"] for r in rows),
                }
                print(
                    f"{count:5} {name:12} first token {statistics.median(ttft):7.1f} ms"
                    f" (best {min(ttft):7.1f})  {statistics.median(rate):6.1f} tokens/s"
                )
            report["cases"].append(case)
    report["load_after"] = os.getloadavg()[0]
    print(f"load {report['load_before']:.1f} to {report['load_after']:.1f}")
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
