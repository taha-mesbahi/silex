#!/usr/bin/env python3
"""Alternate uncached, nonspeculative Metal and MLX-LM runs on one checkpoint."""

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from mlx_reference import measure

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path(os.environ.get("SILEX_HOME", Path.home() / "Library/Caches/silex"))


def power():
    if platform.system() != "Darwin":
        return {}
    source = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    settings = subprocess.check_output(["pmset", "-g"], text=True).splitlines()
    return {
        "supply": source.split("'")[1] if "'" in source else source,
        "mode": next(
            (v.split()[-1] for v in settings if v.strip().startswith("powermode ")),
            None,
        ),
    }


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def chat(text):
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
    )


def workload(case):
    # Reuse the frozen v0.1 inputs verbatim.
    if case == "rainbow":
        return json.loads((ROOT / "benchmarks/m5-pro-qwen3.json").read_text())[
            "prompt"
        ], 96
    if case == "edit":
        return chat(
            json.loads((ROOT / "benchmarks/m5-pro-edit.json").read_text())["prompt"]
        ), 160
    if case == "prefill":
        rows = "\n".join(
            f"Record {i} | route {(i * 13 + 7) % 31} | depot {(i * 7 + 4) % 23}"
            for i in range(1, 33)
        )
        return chat(
            f"{rows}\nWhich depot is listed for record 23? Reply with the number only."
        ), 1
    if case == "workshop":
        return chat(
            "Tu animes un atelier de réparation de vélos de quartier. Rédige en "
            "français une fiche pratique de 350 mots pour les bénévoles qui "
            "accueillent le public. Explique comment organiser la file, prêter "
            "les outils, noter les pièces utilisées et ranger le local en fin "
            "de journée. Ajoute un exemple de dialogue avec une personne qui "
            "vient pour la première fois. Utilise des titres courts."
        ), 256
    return chat(
        "Explique en français à une classe de collège comment fonctionne une écluse. "
        "Décris le passage du bateau dans les deux sens, puis propose une expérience "
        "simple pour illustrer le principe. Utilise au moins 200 mots."
    ), 128


def silex(binary, folder, prompt, cap, runs, backend):
    with tempfile.TemporaryDirectory() as work:
        lines = subprocess.check_output(
            [
                binary,
                "bench",
                prompt,
                "--raw",
                "--backend",
                backend,
                "--model",
                folder,
                "--max-tokens",
                str(cap),
                "--runs",
                str(runs),
                "--speculate",
                "0",
                "--ram-mib",
                "0",
                "--disk-mib",
                "0",
            ],
            text=True,
            env=dict(os.environ, SILEX_HOME=work),
        )
    rows = [json.loads(line) for line in lines.splitlines()]
    for row in rows:
        meta, stats = row["engine"], row["metrics"]
        if (
            meta["backend"] != backend
            or meta["speculate"]
            or meta["draft"]
            or stats["proposed"]
            or sum(stats["cache"].values())
        ):
            raise RuntimeError("expected uncached greedy Metal")
    return rows


def medians(samples):
    return {
        name: statistics.median(row[name] for row in samples)
        for name in ("ttft_ms", "decode_tps", "total_ms")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/silex")
    parser.add_argument("--baseline", type=Path, help="optional older Silex executable")
    parser.add_argument(
        "--backend",
        choices=["metal", "metal-strict"],
        default="metal",
        help="candidate backend (the baseline always uses metal)",
    )
    parser.add_argument("--model", default="qwen3", choices=["qwen", "qwen3"])
    parser.add_argument(
        "--case",
        default="rainbow",
        choices=["rainbow", "edit", "french", "workshop", "prefill"],
    )
    parser.add_argument(
        "--runs", type=int, default=3, help="measured samples per block"
    )
    parser.add_argument("--pairs", type=int, default=1, help="forward + reverse blocks")
    args = parser.parse_args()
    if args.runs < 1 or args.pairs < 1:
        parser.error("runs and pairs must be positive")
    folder = (CACHE / "models" / args.model).resolve()
    prompt, cap = workload(args.case)
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokens = tokenizer.encode(prompt, add_special_tokens=False).ids
    binaries = {"metal": args.binary.resolve()}
    if args.baseline:
        binaries["baseline"] = args.baseline.resolve()
    order = (["baseline"] if args.baseline else []) + ["metal", "mlx_lm"]
    series = {}
    report = {
        "hardware": subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        "ram_gib": int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]))
        // 2**30,
        "os": platform.platform(),
        "model": args.model,
        "sha256": digest(folder / "model.safetensors"),
        "binary_sha256": {k: digest(v) for k, v in binaries.items()},
        "case": args.case,
        "prompt": prompt,
        "prompt_ids": tokens,
        "cap": cap,
        "warmups_per_block": 1,
        "runs_per_block": args.runs,
        "blocks": [],
        "results": series,
    }
    for name in (order + order[::-1]) * args.pairs:
        before = power()
        if name == "mlx_lm":
            rows = measure(folder, prompt, len(tokens), args.runs, cap, report, tokens)
        else:
            backend = args.backend if name == "metal" else "metal"
            rows = silex(binaries[name], folder, prompt, cap, args.runs, backend)
        metrics = [row["metrics"] for row in rows]
        if len(rows) != args.runs or any(
            m["prompt_tokens"] != len(tokens) for m in metrics
        ):
            raise RuntimeError(f"sample count or prompt mismatch in {name}")
        entry = series.setdefault(name, {"ids": rows[0]["ids"], "samples": []})
        if any(row["ids"] != entry["ids"] for row in rows):
            raise RuntimeError(f"greedy tokens changed in {name}")
        if name in binaries:
            entry["engine"] = rows[0]["engine"]
        block = {
            "engine": name,
            "power_before": before,
            "power_after": power(),
            "first_sample": len(entry["samples"]),
            "median": medians(metrics),
        }
        report["blocks"].append(block)
        entry["samples"].extend(metrics)
        entry["median"] = medians(entry["samples"])
        print(name, before, block["median"], file=sys.stderr, flush=True)
    for name, result in series.items():
        ids, other = series["metal"]["ids"], result["ids"]
        result["same_ids_as_metal"] = ids == other
        result["common_prefix_tokens"] = next(
            (i for i, (a, b) in enumerate(zip(ids, other)) if a != b),
            min(len(ids), len(other)),
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.baseline and not series["baseline"]["same_ids_as_metal"]:
        n = series["baseline"]["common_prefix_tokens"]
        message = (
            f"Silex output changed after {n} common tokens. "
            "The JSON includes both outputs."
        )
        if args.backend == "metal":
            message += (
                " Use --backend metal-strict to check the previous reduction order."
            )
        raise SystemExit(message)


if __name__ == "__main__":
    main()
