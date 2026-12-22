#!/usr/bin/env python3
"""Collect bundled Rust package metadata and license files for local distributions."""

import json
import subprocess
from pathlib import Path

target = next(
    line.split(": ", 1)[1]
    for line in subprocess.check_output(["rustc", "-vV"], text=True).splitlines()
    if line.startswith("host: ")
)
data = json.loads(
    subprocess.check_output(
        [
            "cargo",
            "metadata",
            "--format-version",
            "1",
            "--filter-platform",
            target,
            "--locked",
        ]
    )
)
seen = set()
for package in data["packages"]:
    if package["source"] is None:
        continue
    root = Path(package["manifest_path"]).parent
    print(package["name"], package["version"], package.get("license") or "")
    print(package.get("repository") or "https://crates.io/crates/" + package["name"])
    for f in sorted(root.iterdir()):
        if not (
            f.is_file()
            and f.name.lower().startswith(
                ("license", "licence", "notice", "copying", "copyright")
            )
        ):
            continue
        text = f.read_text(errors="replace").strip()
        if text in seen:
            continue
        seen.add(text)
        print(f.name)
        print(text)
    print()
