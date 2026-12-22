#!/bin/sh
# Installs under the current account. Does not edit shell profiles or start a service.
set -eu
cd "$(dirname "$0")"
dest="${SILEX_BIN_DIR:-"$HOME/.local/bin"}"
if [ -f ./Cargo.toml ]; then
  if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
    PATH="$HOME/.cargo/bin:$PATH"
    export PATH
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    printf '%s\n' 'Install stable Rust from https://rustup.rs or use the compiled archive.' >&2
    exit 1
  fi
  cargo build --release --locked
  source_binary=target/release/silex
else
  source_binary=./silex
  if [ -f SHA256SUMS ]; then
    if command -v sha256sum >/dev/null 2>&1; then sha256sum -c SHA256SUMS
    else shasum -a 256 -c SHA256SUMS; fi
  fi
fi
mkdir -p "$dest"
temp=$(mktemp "$dest/.silex.XXXXXX")
trap 'rm -f "$temp"' EXIT
cp "$source_binary" "$temp"
chmod 755 "$temp"
"$temp" --version
mv -f "$temp" "$dest/silex"
printf 'Installed %s\n' "$dest/silex"
if [ "$(uname -s)" = Darwin ]; then
  apps="${SILEX_APPS_DIR:-"$HOME/Applications"}"
  mkdir -p "$apps"
  launcher="$apps/Silex.command"
  cp scripts/launch.command "$launcher"
  chmod 755 "$launcher"
  printf 'Open %s to start the chat.\n' "$launcher"
fi
printf 'Quick start\n  "%s/silex" pull qwen\n  "%s/silex" serve --open\n' "$dest" "$dest"
