#!/bin/sh
# Produce a self-contained, per-user installer without shipping a checkpoint.
set -eu
cd "$(dirname "$0")/.."
# Avoid including local account and checkout names in panic locations.
sep=$(printf '\037')
flags="--remap-path-prefix=$HOME=/build/home${sep}--remap-path-prefix=$(pwd)=/build/silex"
export CARGO_ENCODED_RUSTFLAGS="${CARGO_ENCODED_RUSTFLAGS:+$CARGO_ENCODED_RUSTFLAGS$sep}$flags"
export CARGO_PROFILE_RELEASE_STRIP=symbols
cargo build --release --locked
version=$(target/release/silex --version | awk '{print $NF}')
os=$(uname -s | tr '[:upper:]' '[:lower:]')
name="silex-$version-$os-$(uname -m)"
mkdir -p dist
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
root="$stage/$name"
mkdir -p "$root/scripts" "$root/web"
cp target/release/silex install.sh README.md README.fr.md NOTICE.md SECURITY.md CHANGELOG.md CITATION.cff llms.txt "$root/"
cp -R docs benchmarks "$root/"
cp scripts/memory_bench.py scripts/classic_bench.py scripts/verify_greedy.py scripts/compare_mlx.py scripts/smoke.py scripts/edit_bench.py scripts/mlx_reference.py scripts/synthetic.py scripts/prompt_bench.py "$root/scripts/"
python3 scripts/notices.py > "$root/THIRD_PARTY.txt"
cp web/OFL.txt "$root/web/"
cp LICENSE "$root/"
rm -rf "$root/docs/motion" "$root/docs/github.md" "$root/docs/social.png"
cp src/presets.json "$root/"
sed 's|src/presets.json|presets.json|' NOTICE.md > "$root/NOTICE.md"
if [ "$os" = darwin ]; then
  cp Install.command "$root/"
  cp scripts/launch.command "$root/scripts/"
fi
(cd "$root"; if command -v sha256sum >/dev/null 2>&1; then sha256sum silex; else shasum -a 256 silex; fi > SHA256SUMS)
if [ "$os" = darwin ]; then
  dest="$(pwd)/dist"
  (cd "$stage"; zip -q -X -r "$stage/archive.zip" "$name")
  mv "$stage/archive.zip" "$dest/$name.zip"
  (cd "$dest"; shasum -a 256 "$name.zip" > "$name.zip.sha256")
else
  tar czf "dist/$name.tar.gz" -C "$stage" "$name"
  (cd dist; sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
fi
