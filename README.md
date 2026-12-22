<p align="center"><img src="docs/mark.svg" width="56" alt=""></p>
<h1 align="center">Silex</h1>
<p align="center"><strong>Local LLM inference in Rust, with a live view of every generation.</strong></p>
<p align="center"><a href="README.fr.md">Français</a> · <a href="#quick-start">Quick start</a> · <a href="docs/architecture.md">Inside the engine</a> · <a href="benchmarks/v0.3/README.md">Measurements</a> · <a href="docs/api.md">API</a></p>

Silex compiles Metal kernels for your model and streams the answer from a local Rust executable. Watch the time to first token, generation speed and cache hits in the built-in chat. The same binary also serves two streaming text APIs.

**New in v0.3** · Faster Q4 prompt processing and decoding on Apple Silicon. On our M5 Pro, Silex led MLX-LM in median decode speed on four Qwen3 4B tasks. MLX-LM returned the first token sooner. [See the results and trade-offs](#classic-generation-in-v03).

![Silex running Qwen3 4B on an Apple M5 Pro, with live speed, context and cached token counts](docs/chat.png)

*The screenshot shows a v0.1 session on this Mac. The second request reused 43 tokens from RAM. This is one interactive run. The benchmark below uses a different, fixed prompt.*

## Quick start

From a checkout with [stable Rust](https://rustup.rs/) and a native linker, run the following commands. The first download is about 285 MB. On macOS, the source build uses the Xcode command line tools. On Linux, install the OpenSSL development headers and `pkg-config`.

```sh
./install.sh
"$HOME/.local/bin/silex" pull qwen
"$HOME/.local/bin/silex" serve --speculate 0 --open
```

Open [127.0.0.1:8787](http://127.0.0.1:8787) and send a message. The page, fonts and API are all in the executable. Stop the server with Ctrl+C.

**For a better conversation**, use Qwen3 4B. The smaller model is useful for quick experiments but can repeat itself.

```sh
export PATH="$HOME/.local/bin:$PATH"
silex pull qwen3
silex serve --model qwen3 --speculate 0 --open
```

On macOS, `Install.command` installs the binary for the current user, adds `~/Applications/Silex.command` and starts the chat. The launcher uses classic decoding and prefers Qwen3 if already present. A [packaging script](scripts/package.sh) makes a local archive with the compiled binary. It does not sign with a Developer ID or notarize the archive.

## Classic generation in v0.3

We compared the same Qwen3 4B Instruct 2507 checkpoint with one active sequence, no speculation and no prefix reuse. On an M5 Pro with 48 GiB of memory, v0.3 cut the time to first token by **15–18%** relative to v0.2. After that token, Silex generated **1.3–12.8%** more tokens per second than MLX-LM in these runs.

| Qwen3 4B · median tokens/s | Silex 0.2 | Silex 0.3 | MLX-LM | First token 0.3 / MLX-LM |
|---|---:|---:|---:|---:|
| Rainbow explanation · 96 tokens | 49.7 | **58.7** | 53.2 | 275 / 107 ms |
| Python edit · 87 tokens | 58.7 | **63.0** | 55.8 | 499 / 208 ms |
| French explanation · 128 tokens | 51.5 | **59.6** | 54.7 | 320 / 156 ms |
| Workshop guide in French · 256 tokens | 49.5 | **54.5** | 53.8 | 500 / 179 ms |

We measured six or eight runs per engine and reversed the order halfway through. MLX-LM finished the edit and workshop guide sooner. Total times were within 1.3% on the other two prompts. The small margins and run-to-run variation limit what one machine can tell us. [Timings, model hashes, raw outputs and reproduction steps](benchmarks/v0.3/README.md).

**Output fidelity.** The default Metal path matched v0.2 on all 696 generated tokens in 14 returning regression cases. A new workshop prompt split after 134 matching tokens. The accelerated kernel changes FP32 rounding. With `--backend metal-strict`, the previous reduction order matched all 952 tokens across 15 cases. [Quality checks and limitations](benchmarks/v0.3/README.md#quality-checks).

## What changes inside the engine?

- **Q4 prompt processing** decodes 8 × 8 weight tiles into registers for full pages and shares rows across four positions for the final chunk.
- **Q4 decode** shares activation loads and partial sums across output rows on wide models. Fusing Q/K/V and the two SwiGLU branches removes 108 Metal dispatches per token on Qwen3 4B. FP32 accumulation and the original KV precision are preserved.
- **Classic generation** uses `--speculate 0`. Metal queues two dependent steps and resolves ties with the smallest token ID. Rust can stream the last token while the GPU evaluates the next one.
- **Repeated prompts** reuse INT8 attention state in RAM or on disk. A partial page at the prompt boundary lets Silex reuse 45 tokens of a 46-token request, then compute fresh logits.
- **Prompt lookup** is useful when the reply repeats the input. Try `--speculate 4`, the CLI default, to verify up to four proposals together. The [original v0.1 experiments](benchmarks/README.md#code-edit) include a Python edit, acceptance counts and prefix-cache timings.

## Try the engine

| Preset | Download | What it exercises |
|---|---:|---|
| [`qwen`](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) | 285 MB | Fast setup, packed Q4, grouped-query attention |
| [`qwen3`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | 2.3 GB | Chat, per-head Q/K normalization, 128-wide heads |
| [`smol`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 271 MB | BF16 input and per-matrix Q4/Q8 decisions |

```sh
silex run "Why is the sky blue?" --model qwen3 --speculate 0 --json
silex run "Why is the sky blue?" --model qwen3 --speculate 0 --backend metal-strict
silex pull smol
silex inspect --model smol
silex run "Write a two-line poem" --model smol --precision mixed
silex bench "Explain binary search in detail" --runs 5 --speculate 0
silex bench "Explain binary search in detail" --runs 5 --speculate 0 --reuse
```

On SmolLM2, the mixed policy kept **71 matrices at Q8** and packed **140 at Q4**, using 96,436,224 bytes for those matrices. `inspect` shows the reason for each choice. Packed MLX weights keep their existing bit width.

### Connect a client

```sh
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"silex","messages":[{"role":"user","content":"Explain a KV cache."}],"temperature":0,"stream":true}'
```

The server also provides `POST /v1/messages`, `GET /v1/models` and `GET /health`. [Text API details and event formats](docs/api.md).

## Current scope

| Path | Implementation and evidence |
|---|---|
| Metal | Specialized Q4/Q8 projections, tiled prefill, online attention and GPU token feedback. Tested on an M5 Pro. |
| CPU | Rust reference path with parallel row products. Tested on macOS ARM64. |
| Vulkan | Optional WGSL projections with CPU orchestration. Tested through MoltenVK on the same Mac. |
| CUDA | Optional NVRTC projection kernels with CPU orchestration. Rust feature compiled. NVIDIA execution remains unverified. |
| Speculation | Prompt lookup or a compatible draft model. Metal verifies candidates in one causal batch. Benefit varies with acceptance. |
| Sparse experts | Experimental Qwen3-MoE CPU routing, lazy packing, concurrent experts and next-layer prefetch. Tested on a synthetic fixture. |

**Alpha constraints.** One request at a time, greedy text generation and a fixed ChatML template. The loader accepts a subset of Llama, Qwen2, Qwen3 and Qwen3-MoE SafeTensors. No GGUF, multimodal inference, tools or continuous batching. [Supported layouts, flags and design trade-offs](docs/architecture.md).

**Local data.** The server listens on IPv4 loopback without authentication. Model files and unencrypted reusable KV pages live under `SILEX_HOME` or the platform cache directory. Use `--disk-mib 0` to avoid reading and writing disk pages, and add `--ram-mib 0` to disable prefix reuse. Starting a new chat clears the visible transcript only.

## Development

```sh
cargo test --locked
cargo clippy --locked --all-features --all-targets -- -D warnings
cargo build --release --locked
python3 scripts/smoke.py --model qwen
```

The default Rust tests build small checkpoints offline. The two optional Metal quality tests require the local 4B preset. The optional smoke test needs the downloaded `qwen` preset. Python is used for testing, comparisons and release notices. MLX-LM is an optional benchmark dependency. For performance work, please include the model hash, hardware, context length, cache state, sample count and output IDs.

[Architecture](docs/architecture.md) · [Benchmark protocol](benchmarks/README.md) · [Third-party materials](NOTICE.md)


## License

Silex is released under the [MIT License](LICENSE). Model weights, fonts and third-party libraries retain their own licenses.
