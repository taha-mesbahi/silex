#!/usr/bin/env python3
"""Check exact token and stop parity against an earlier Silex executable."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

from classic_bench import workload

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("SILEX_HOME", Path.home() / "Library/Caches/silex"))

CASES = [
    ("qwen3", "mixed", 1, "Complete this sentence with a colour. The sky is"),
    ("qwen3", "mixed", 40, "Réponds uniquement par le résultat de 17 × 23."),
    (
        "qwen3",
        "mixed",
        64,
        "Return only a JSON object with the keys city and year for this sentence. The event took place in Tangier in 2024.",
    ),
    (
        "qwen3",
        "mixed",
        64,
        "Traduis en anglais sans commentaire. Le train a du retard, mais nous arriverons avant la nuit.",
    ),
    (
        "qwen3",
        "mixed",
        96,
        "Write a Python function that returns the number of unique pairs of integers whose sum equals a target. Include repeated values in your reasoning.",
    ),
    ("qwen", "mixed", 32, "What is the capital of Italy? Reply with the name only."),
    ("qwen", "mixed", 64, "Describe a walk through a forest after a rainstorm."),
    ("smol", "mixed", 32, "Write a list of four kinds of fruit."),
    ("smol", "q4", 32, "Write a list of four kinds of fruit."),
    ("smol", "q8", 32, "Write a list of four kinds of fruit."),
]


def run(binary, folder, precision, cap, prompt, work, raw, backend="metal"):
    result = json.loads(
        subprocess.check_output(
            [
                binary,
                "run",
                prompt,
                *(["--raw"] if raw else []),
                "--model",
                folder,
                "--precision",
                precision,
                "--backend",
                backend,
                "--speculate",
                "0",
                "--max-tokens",
                str(cap),
                "--json",
                "--ram-mib",
                "0",
                "--disk-mib",
                "0",
            ],
            text=True,
            env=dict(os.environ, SILEX_HOME=work),
        )
    )
    return result["engine"]["version"], {
        "ids": result["ids"],
        "finish_reason": result["metrics"]["finish_reason"],
        "text": result["text"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/silex")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument(
        "--backend",
        choices=["metal", "metal-strict"],
        default="metal",
        help="candidate backend (the baseline always uses metal)",
    )
    parser.add_argument(
        "--include-benchmarks",
        action="store_true",
        help="also check all five classic benchmark prompts",
    )
    args = parser.parse_args()
    checks = []
    hashes = {}
    cases = [(*case, False) for case in CASES]
    if args.include_benchmarks:
        for case in ("rainbow", "edit", "french", "workshop"):
            prompt, cap = workload(case)
            cases.append(("qwen3", "mixed", cap, prompt, True))
            if case == "rainbow":
                cases.append(("qwen", "mixed", cap, prompt, True))
    with tempfile.TemporaryDirectory() as work:
        for model, precision, cap, prompt, raw in cases:
            folder = (CACHE / "models" / model).resolve()
            if model not in hashes:
                with (folder / "model.safetensors").open("rb") as f:
                    hashes[model] = hashlib.file_digest(f, "sha256").hexdigest()
            inputs = folder, precision, cap, prompt, work, raw
            old, reference = run(args.baseline.resolve(), *inputs)
            new, candidate = run(args.binary.resolve(), *inputs, backend=args.backend)
            if candidate != reference:
                raise RuntimeError(
                    f"Different greedy output on {model} {precision} {prompt!r}"
                )
            checks.append(
                dict(
                    model=model,
                    precision=precision,
                    cap=cap,
                    prompt=prompt,
                    raw=raw,
                    **reference,
                )
            )
    print(
        json.dumps(
            {
                "baseline": old,
                "matched": new,
                "backend": args.backend,
                "sha256": hashes,
                "tokens": sum(len(c["ids"]) for c in checks),
                "checks": checks,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
