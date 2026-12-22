#!/bin/sh
set -eu
silex="${SILEX_BIN_DIR:-"$HOME/.local/bin"}/silex"
model="${SILEX_MODEL:-qwen}"
if [ -z "${SILEX_MODEL:-}" ] && [ -f "${SILEX_HOME:-"$HOME/Library/Caches/silex"}/models/qwen3/model.safetensors" ]; then
    model=qwen3
fi
"$silex" pull "$model"
printf '%s\n' 'Leave this window open while chatting. Press Control-C to stop Silex.'
exec "$silex" serve --model "$model" --speculate 0 --open
