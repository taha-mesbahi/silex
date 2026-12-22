# Changelog

## 0.5.0

Silex 0.5 returns the first token 1.9 to 2.8 times faster than 0.4 on an M5 Pro. These measurements use random weights with the shapes of Qwen3 4B and 8B. MLX-LM is still faster on prompts of 128 tokens and more. Real checkpoints have not been measured with this version yet.

**New**

- Prompt projections and attention on the matrix units of M5 GPUs, with a fallback
- A check of the prompt kernels at each start. Silex refuses a GPU path that returns wrong numbers
- `silex fit`, layer streaming and an expert cache for models larger than the memory budget
- Presets for Qwen3 8B, 14B, 32B and 30B-A3B
- Temperature, top-p, seed and stop sequences in the command line and both APIs
- A thinking switch for hybrid Qwen3 models, off by default
- Message content as a list of text parts, and errors in JSON
- Downloads that resume, with a disk space check and HTTPS only

**Changed**

- Prefix pages saved by earlier versions are ignored
- The prefix folder is readable by your account only

[Measurements and limits](benchmarks/v0.5/README.md)

The macOS archive contains the executable and a per-user installer. It is not notarized and contains no model.

## 0.4.0

Not published separately. It introduced the memory planner, layer streaming, the expert cache and the larger Qwen3 presets. [Measurements](benchmarks/v0.4/README.md)

## 0.3.0

Faster Q4 decoding and prompt processing on Metal, and the `metal-strict` backend. [Measurements](benchmarks/v0.3/README.md)

## 0.2.0

Fused projections and GPU token feedback. [Measurements](benchmarks/v0.2/README.md)

## 0.1.0

First version: Q4 and Q8 kernels, reusable attention state, prompt lookup, chat and APIs. [Measurements](benchmarks/README.md)
