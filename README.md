<p align="center"><img src="docs/mark.svg" width="56" alt=""></p>
<h1 align="center">Silex</h1>
<p align="center"><strong>A local LLM inference engine for Apple Silicon, written in Rust and Metal.</strong></p>
<p align="center"><a href="https://taha-mesbahi.github.io/silex/">Website</a> · <a href="README.fr.md">Français</a> · <a href="#quick-start">Quick start</a> · <a href="docs/architecture.md">Inside the engine</a> · <a href="benchmarks/README.md">Measurements</a> · <a href="docs/api.md">API</a> · <a href="SECURITY.md">Security</a></p>

Silex runs language models on your Mac and shows what each answer costs: time to first token, tokens per second, memory and cache hits. One executable contains the engine, the chat and two streaming APIs. It has no telemetry and needs no account.

- **Written from scratch.** Silex generates its own Metal kernels for each model. It does not wrap MLX or llama.cpp.
- **Fits large models.** `silex fit` tells you what your Mac can run. A 30B mixture of experts ran in 6.2 GiB instead of 16.3, at a lower speed.
- **Uses the M5 matrix units.** The first token arrives about twice as fast as with Silex 0.4.
- **Honest numbers.** Every figure links to raw data, including the cases where MLX-LM wins.

![A chat with Qwen3 4B in Silex, with speed, context and cached tokens on the right](docs/chat.png)

*A real session with Qwen3 4B on an M5 Pro, recorded with version 0.1. The second request reused 43 tokens from RAM.*

## Quick start

You need an Apple Silicon Mac, [stable Rust](https://rustup.rs/) and the Xcode command line tools. The first model is a 285 MB download.

```sh
git clone https://github.com/taha-mesbahi/silex
cd silex
./install.sh
export PATH="$HOME/.local/bin:$PATH"
silex pull qwen
silex serve --speculate 0 --open
```

The chat opens at [127.0.0.1:8787](http://127.0.0.1:8787). Press Ctrl+C to stop it.

The small model is good for a first try but repeats itself. For real conversations, use Qwen3 4B (2.3 GB):

```sh
silex pull qwen3
silex serve --model qwen3 --speculate 0 --open
```

### Without Rust

The [latest release](https://github.com/taha-mesbahi/silex/releases/latest) has a compiled version for Apple Silicon. Check its digest, then install it for your account:

```sh
curl -LO https://github.com/taha-mesbahi/silex/releases/download/v0.5.0/silex-0.5.0-darwin-arm64.zip
curl -LO https://github.com/taha-mesbahi/silex/releases/download/v0.5.0/silex-0.5.0-darwin-arm64.zip.sha256
shasum -a 256 -c silex-0.5.0-darwin-arm64.zip.sha256
unzip silex-0.5.0-darwin-arm64.zip
cd silex-0.5.0-darwin-arm64
./install.sh
```

Continue with `export PATH`, `silex pull` and `silex serve` above. The build is not notarized by Apple. If you download it with a browser instead, macOS blocks it until you allow it in System Settings → Privacy & Security.

From a source folder, you can also double-click `Install.command`. It installs Silex and starts the chat. On Linux, the CPU path needs the OpenSSL headers and `pkg-config`.

## First token in v0.5

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/first-token-en.png">
  <img src="docs/first-token-en.gif" alt="Time to first token on a 2,000-token prompt: Silex 0.4 takes 4.15 s, Silex 0.5 takes 2.09 s, MLX-LM takes 0.74 s">
</picture>

| Median time to first token | Prompt | Silex 0.4 | Silex 0.5 | MLX-LM |
|---|---:|---:|---:|---:|
| Qwen3 4B shape | 32 tokens | 93 ms | **42 ms** | 39 ms |
| | 128 tokens | 240 ms | **112 ms** | 66 ms |
| | 512 tokens | 893 ms | **470 ms** | 194 ms |
| | 2,000 tokens | 4,148 ms | **2,089 ms** | 743 ms |
| Qwen3 8B shape | 32 tokens | 183 ms | **66 ms** | 69 ms |
| | 512 tokens | 1,635 ms | **842 ms** | 341 ms |

These runs use random weights with the shapes of the real models, on an M5 Pro with 48 GiB. **MLX-LM remains faster on longer prompts** because it rounds activations to 16 bits. Silex splits each one into two 16-bit halves, which costs a second pass and keeps the precision. Version 0.5 has not been measured on real checkpoints yet. [Method, precision and limits](benchmarks/v0.5/README.md).

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/split-en.png">
  <img src="docs/split-en.gif" alt="An activation is split into two 16-bit halves, multiplied by 4-bit weights and summed in 32 bits. The relative error is 0.00000019, against 0.00028 with one half.">
</picture>

## Large models and memory

```sh
silex fit
silex pull qwen3-30b-a3b
silex serve --model qwen3-30b-a3b --memory-mib 6400 --context 512 --speculate 0 --open
```

`silex fit` downloads nothing. It reads your free memory and shows how each model would run. When a model does not fit, Silex streams its layers from disk or keeps only the recently used experts.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/experts-en.png">
  <img src="docs/experts-en.gif" alt="Silex keeps 43 of 128 experts per layer. Process memory drops from 16.28 to 6.19 GiB.">
</picture>

| Real checkpoint, v0.4 | Memory | Tokens/s | MLX-LM tokens/s |
|---|---:|---:|---:|
| Qwen3 4B | 2.3 GiB | 73.6 | 75.7 |
| Qwen3 8B | 4.5 GiB | 35.3 | 29.3 |
| Qwen3 14B | 8.0 GiB | 18.1 | 15.8 |
| Qwen3 32B | 17.4 GiB | 6.9 | 6.5 |
| Qwen3 30B-A3B | 16.3 GiB | 113.1 | 59.3 |
| Qwen3 30B-A3B, small expert cache | 6.2 GiB | 27.4 | |

One short prompt, medians of three runs, in a lower power mode than the table above. MLX-LM returned the first token sooner on every dense model. [All results and caveats](benchmarks/v0.4/README.md).

## Models

| Preset | Download | Notes |
|---|---:|---|
| [`qwen`](https://huggingface.co/mlx-community/Qwen2.5-0.5B-Instruct-4bit) | 285 MB | Quick first try |
| [`qwen3`](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) | 2.3 GB | Best start for chat |
| [`qwen3-8b`](https://huggingface.co/mlx-community/Qwen3-8B-4bit) | 4.6 GB | Optional thinking with `--think` |
| [`qwen3-14b`](https://huggingface.co/mlx-community/Qwen3-14B-4bit) | 8.3 GB | Optional thinking |
| [`qwen3-32b`](https://huggingface.co/mlx-community/Qwen3-32B-4bit) | 18.4 GB | Optional thinking |
| [`qwen3-30b-a3b`](https://huggingface.co/mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit) | 17.2 GB | Mixture of experts, fast for its size |
| [`smol`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | 271 MB | Shows how Silex picks 4 or 8 bits per matrix |

Downloads resume after an interruption. Silex checks the SHA-256 digest of every file before using it. `--model <folder>` loads your own compatible SafeTensors checkpoint.

## Command line

```sh
silex run "Why is the sky blue?" --model qwen3 --speculate 0
silex run "Name a bakery" --model qwen3 --temperature 0.8 --top-p 0.9 --seed 7
silex run "List three fruits" --model qwen3 --stop "3." --json
silex inspect --model smol
silex bench "Explain binary search in detail" --runs 5 --speculate 0
```

Answers are greedy unless you set a temperature. `--backend metal-strict` keeps the original order of floating-point operations and never uses the matrix units.

## Connect an app

```sh
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"silex","messages":[{"role":"user","content":"Explain a KV cache."}],"stream":true}'
```

Silex accepts text requests in the OpenAI and Anthropic formats, with streaming, sampling, seeds and stop sequences. [Routes, options and errors](docs/api.md).

## How it works

- **Memory planner.** Silex counts weights, context, scratch buffers and cached prompts before loading. It reads packed weights straight into Metal buffers.
- **Prompt reading.** On M5 GPUs, matrix products and attention use the matrix units. Pages of 64 tokens are queued two at a time so the GPU waits less.
- **Generation.** One dispatch computes the query, key and value projections. Another computes both feed-forward branches. The GPU feeds each predicted token to the next step.
- **Prompt reuse.** Attention state is saved in 8 bits, in RAM and on disk. A repeated or extended prompt skips what was already read.
- **Speculation.** `--speculate 4`, the command line default, proposes tokens found in the prompt and verifies them together. It helps when the answer copies the input.
- **Startup check.** The matrix kernels are checked against reference results at each start. Silex falls back to the older kernels if a check fails.

[Architecture and design trade-offs](docs/architecture.md)

## Limits

Silex is alpha software.

- One request at a time, text only. No GGUF, images, tools or batching.
- Qwen3, Qwen2, Qwen3-MoE and part of the Llama family, with a ChatML template.
- Tested on one M5 Pro. M1 to M4 Macs use the previous kernels, checked at each start, and have not been measured.
- Vulkan is experimental. CUDA compiles but has never run on an NVIDIA GPU.
- The API has no password. It listens on your machine only. Cached prompts are stored unencrypted in a private folder. `--disk-mib 0` turns that off. [Security notes](SECURITY.md).

## Development

```sh
cargo test --release --locked
cargo clippy --locked --all-features --all-targets -- -D warnings
```

The tests build small models offline. Three of them need the local `qwen3` preset and are skipped by default. For a performance change, please share the hardware, model hash, context length, number of runs and output IDs. [Benchmark protocol](benchmarks/README.md) · [Third-party materials](NOTICE.md) · [Changelog](CHANGELOG.md)

## Author

Made by **[Taha MESBAHI](https://www.linkedin.com/in/tahamesbahi/)** ([LinkedIn](https://www.linkedin.com/in/tahamesbahi/), [GitHub](https://github.com/taha-mesbahi)).

Released under the [MIT License](LICENSE). Models, fonts and libraries keep their own licenses.
