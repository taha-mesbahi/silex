# GitHub project description

**Suggested repository name** · `silex-inference`

**About** · A local LLM engine in Rust with runtime-compiled Metal kernels, mixed Q4/Q8 weights, reusable INT8 KV pages and a bilingual chat that shows live performance.

**Topics** · `rust` `llm-inference` `apple-silicon` `metal` `quantization` `speculative-decoding` `kv-cache` `safetensors` `local-llm`

## Release notes for v0.3.0

Silex 0.3 speeds up classic Q4 decoding and prompt processing on Apple Silicon. On our 48 GiB M5 Pro, it decoded Qwen3 4B at 54.5–63.0 tokens/s across four prompts, 1.3–12.8% ahead of MLX-LM in median throughput. Time to first token fell by 15–18% from the remeasured 0.2 baseline. MLX-LM returned the first token sooner in every test and finished two of the four requests sooner.

The default Metal path kept all 696 output IDs across 14 previous checks. A longer French prompt diverged from 0.2 after 134 tokens. Choose `--backend metal-strict` for the previous FP32 reduction order. It matched all 952 IDs across the 15 cases. The macOS launcher selects classic decoding. Use `--speculate 0` for the same path from the CLI.

[Measurements, quality checks and reproduction steps](../benchmarks/v0.3/README.md)

The Apple Silicon archive includes the executable and a per-user installer. It is not notarized. The archive excludes model weights. Silex downloads the selected preset and verifies its SHA-256 digest on first use.

This release is for experimentation with local text inference. One request runs at a time. CUDA execution and large real-world sparse checkpoints still need hardware testing.
