#!/usr/bin/env python3
"""Measure resident and constrained Metal runs with real sharded checkpoints."""

import argparse
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from classic_bench import CACHE, ROOT, chat, digest, medians, power, workload
from mlx_reference import measure

PLANETS = "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune"


def correct_planets(text):
    return [
        item.strip() for item in text.strip().rstrip(".").split(",")
    ] == PLANETS.split(", ")


def profile(binary, folder, prompt, args, limit, reuse, cap):
    cmd = [
        "/usr/bin/time",
        "-l",
        str(binary.resolve()),
        "bench",
        prompt,
        "--raw",
        "--model",
        str(folder),
        "--backend",
        "metal",
        "--context",
        "512",
        "--max-tokens",
        str(cap),
        "--runs",
        str(args.runs),
        "--speculate",
        "0",
        "--disk-mib",
        "0",
        "--ram-mib",
        "64" if reuse else "0",
    ]
    if limit:
        cmd.extend(["--memory-mib", str(limit)])
    if reuse:
        cmd.append("--reuse")
    with tempfile.TemporaryDirectory() as work:
        start = perf_counter()
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            env=dict(os.environ, SILEX_HOME=work),
        )
        wall = perf_counter() - start
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    raw = [json.loads(line) for line in proc.stdout.splitlines()]
    samples = [e["metrics"] for e in raw]
    if len(samples) != args.runs or any(
        x["proposed"]
        or sum(x["cache"].values()) != (x["prompt_tokens"] if reuse else 0)
        or x.get("first_token_reused", False) != reuse
        for x in samples
    ):
        raise RuntimeError("unexpected sample count, speculation or prefix reuse")
    if any(row["ids"] != raw[0]["ids"] for row in raw):
        raise RuntimeError("unstable greedy output")

    def field(name):
        return int(re.search(r"(\d+)\s+" + name, proc.stderr)[1])

    return {
        "engine": raw[0]["engine"],
        "median": medians(samples),
        "samples": samples,
        "ids": raw[0]["ids"],
        "peak_footprint_bytes": field("peak memory footprint"),
        "max_rss_bytes": field("maximum resident set size"),
        "wall_seconds_including_load_and_warmup": wall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--case", choices=["planets", "workshop"], default="planets")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/silex")
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--resident-mib", type=int, required=True)
    parser.add_argument("--limited-mib", type=int)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--mlx", action="store_true")
    args = parser.parse_args()
    if args.runs < 1 or platform.system() != "Darwin":
        parser.error("requires macOS and positive sample count")
    from tokenizers import Tokenizer

    folder = (CACHE / "models" / args.model).resolve()
    prompt = chat(
        "Return only the eight planet names in order from the Sun, separated by commas. Use English."
    )
    cap = 32
    if args.case == "workshop":
        prompt, cap = workload("workshop")
    if args.model in ("qwen3-8b", "qwen3-14b", "qwen3-32b"):
        prompt += "<think>\n\n</think>\n\n"
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    reports = {}
    report = {
        "hardware": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "ram_gib": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
        // 2**30,
        "os": platform.platform(),
        "model": args.model,
        "prompt": prompt,
        "prompt_ids": tokens,
        "cap": cap,
        "expected": PLANETS if args.case == "planets" else None,
        "warmups": 1,
        "runs": args.runs,
        "sha256": {p.name: digest(p) for p in sorted(folder.glob("*.safetensors"))},
        "binary_sha256": digest(args.binary),
        "results": reports,
    }
    cases = []
    if args.baseline:
        report["baseline_sha256"] = digest(args.baseline)
        cases.append(("baseline", args.baseline, None))
    cases.append(("resident", args.binary, args.resident_mib))
    if args.limited_mib:
        cases.append(("limited", args.binary, args.limited_mib))
    if args.reuse:
        cases.append(("repeat", args.binary, args.resident_mib))
    if args.mlx:
        cases.append(("mlx_lm", None, None))
    for name, binary, limit in cases:
        before = power()
        if name == "mlx_lm":
            rows = measure(folder, prompt, len(tokens), args.runs, cap, report, tokens)
            if any(row["ids"] != rows[0]["ids"] for row in rows):
                raise RuntimeError("MLX-LM changed its output")
            samples = [r["metrics"] for r in rows]
            entry = {
                "ids": rows[0]["ids"],
                "median": medians(samples),
                "samples": samples,
            }
        else:
            entry = profile(binary, folder, prompt, args, limit, name == "repeat", cap)
            if name in ("resident", "limited"):
                mode = entry["engine"]["memory"]["mode"]
                if (mode == "resident") != (name == "resident"):
                    raise RuntimeError(f"unexpected memory plan {mode} at {limit} MiB")
        entry["power_before"] = before
        entry["power_after"] = power()
        entry["text"] = tokenizer.decode(entry["ids"])
        if report["expected"] is not None:
            entry["correct"] = correct_planets(entry["text"])
        if any(s["prompt_tokens"] != len(tokens) for s in entry["samples"]):
            raise RuntimeError("mismatched prompt length")
        reports[name] = entry
        print(
            args.model,
            name,
            entry["text"][:80],
            entry["median"],
            entry.get("peak_footprint_bytes"),
            file=sys.stderr,
            flush=True,
        )
    ref = reports["resident"]
    for entry in reports.values():
        entry["same_ids_as_resident"] = ref["ids"] == entry["ids"]
    print(json.dumps(report, indent=2))
    if any(
        not entry["same_ids_as_resident"]
        or any(
            s["finish_reason"] != ref["samples"][0]["finish_reason"]
            for s in entry["samples"]
        )
        for name, entry in reports.items()
        if name != "mlx_lm"
    ):
        raise SystemExit("Silex output changed across plans or versions")
    if report["expected"] and not ref["correct"]:
        raise SystemExit("Silex did not return the expected eight planets in order")


if __name__ == "__main__":
    main()
