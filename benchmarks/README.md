# Silex measurements

**[Silex 0.5 · time to first token](v0.5/README.md)** compares prompt processing with 0.4 and MLX-LM on synthetic checkpoints that anyone can rebuild without a download.

**[Silex 0.4 · memory and latency on the M5 Pro](v0.4/README.md)** covers five Qwen3 models from 4B to 32B, including 30B-A3B. Compare memory budgets, prompt processing, sustained generation and output fidelity.

[The 0.3 report](v0.3/README.md) compares Silex 0.3, Silex 0.2 and MLX-LM on five workloads. It includes first-token and total latency, decode speed, token IDs and a small next-token loss comparison.

[The 0.2 report](v0.2/README.md) compares Silex 0.1, Silex 0.2 and MLX-LM in an earlier session. Compare engines within the same session because power and thermal conditions can affect the results.

## Silex 0.1 · original M5 Pro experiments

We measured two workloads on one laptop. A free-form prompt tests uncached generation and prefix reuse. A [code edit](#code-edit) tests how much the engine gains from proposing tokens found in the input.

| Engine and mode | Qwen2.5 0.5B · TTFT | Decode | Qwen3 4B · TTFT | Decode |
|---|---:|---:|---:|---:|
| Silex Metal, no reuse | 25.13 ms | 363.4 tok/s | 154.19 ms | 71.2 tok/s |
| Silex Metal, prompt lookup | 25.34 ms | 362.2 tok/s | 153.61 ms | 66.7 tok/s |
| Silex Metal, RAM reuse | 2.68 ms | 362.3 tok/s | 14.54 ms | 68.0 tok/s |
| Silex Metal, disk reuse | 3.19 ms | 373.9 tok/s | 17.56 ms | 67.1 tok/s |
| MLX-LM, no reuse | 14.10 ms | 311.3 tok/s | 46.06 ms | 88.6 tok/s |

Raw runs with model hashes and generated token IDs are in [Qwen2.5 0.5B](m5-pro-qwen.json) and [Qwen3 4B](m5-pro-qwen3.json).

## Method

- Apple M5 Pro, 48 GiB, macOS 27.2.1, Rust release profile. MLX 0.33.0 and MLX-LM 0.32.2. Both engines read the same local Q4 checkpoint for each model.
- The script supplies the same raw ChatML string, containing a 46-token request to explain rainbows. Each mode gets one warmup, then five measured runs. One request at a time, greedy decoding, 96 output tokens. Values are medians, rounded for display.
- TTFT means elapsed time from the tokenized prompt to the first prediction. Silex records it when the initial forward pass returns. MLX-LM is timed at the Python streaming iterator. Model loading, compilation, tokenization and HTTP are excluded. This is a runtime-level comparison with different host overheads.
- Decode speed counts the following 95 tokens divided by the time between first and last token. The timings include host detokenization during generation. Full elapsed times are also recorded.
- The baseline, RAM and disk runs disable speculation. The lookup series allows up to four proposals. It accepted 5 of 18 proposals on Qwen2.5 and 0 of 10 proposals on Qwen3. Compare the resulting throughput before enabling it for a new workload.
- Each reuse series starts with an empty private directory, then populates its cache during warmup. RAM mode disables the disk tier. Disk mode disables the reusable RAM tier. The active KV buffer remains in memory. OS file-cache hits are possible. No physical SSD cold-read claim follows from this test.
- The two reuse rows are within-Silex comparisons. There is no MLX-LM prefix-reuse baseline in this experiment. Neither the oMLX server nor Herbert was run.

## Interpreting the results

On Qwen2.5, MLX-LM decode throughput fell from 381.0 to 281.9 tokens/s over five samples. In earlier development runs it exceeded 400 tokens/s on the same laptop. The 0.5B ranking is sensitive to test conditions.

On Qwen3, restoring 45 tokens cut median first-token latency by about 91% from RAM and 89% via the disk path. Median elapsed time changed from 1492 ms without reuse to 1412 ms with RAM reuse. Longer generations still spend most of their time decoding.

Silex produced the same IDs in all four modes on each checkpoint. Against MLX-LM the common output prefix was **0 of 96** on Qwen2.5 and **26 of 96** on Qwen3. Identical weights do not imply identical arithmetic, particularly with INT8 KV storage, FP32 reductions and different kernels. The cause of the first divergent logit has not been isolated. Neither perplexity nor benchmark accuracy was measured.

## Code edit

A second experiment asks Qwen3 4B to rename one Python function, preserving its body. The 135-token ChatML prompt has many reusable spans, so this is deliberately favorable to prompt lookup. There is no prefix reuse between requests. The maximum output is 160 tokens. All three series ended after the same 87 generated token IDs.

| Mode | Time to first token | Decode | Median total | Total range |
|---|---:|---:|---:|---:|
| Silex greedy | 377 ms | 68.5 tok/s | 1,655 ms | 1,601–1,675 ms |
| Silex with lookup | 379 ms | 136.9 tok/s | 1,007 ms | 986–1,080 ms |
| MLX-LM greedy | 83 ms | 87.1 tok/s | 1,093 ms | 1,071–1,110 ms |

The median elapsed time with lookup was 39% lower than Silex greedy and 7.9% lower than MLX-LM greedy. The two fastest series overlap in range. The experiment compares the default MLX-LM greedy path with an optimization turned on in Silex. It does not evaluate speculative MLX-LM. We used these same prompts while tuning the kernels. These results apply to the measured workloads. A broader speed claim would require a held-out test set.

[Raw code-edit samples, exact prompt and IDs](m5-pro-edit.json). Repeat with the environment below using `.venv/bin/python scripts/edit_bench.py --mlx`. Omitting `--mlx` compares the two Silex modes alone.

## Run locally

From the repository root on Apple Silicon with Python 3.11 or newer, create an isolated environment for the optional comparator. No Python environment is needed by Silex itself.

```sh
cargo build --release --locked
target/release/silex pull qwen
target/release/silex pull qwen3
python3 -m venv .venv
.venv/bin/python -m pip install mlx==0.33.0 mlx-lm==0.32.2
.venv/bin/python scripts/compare_mlx.py --model qwen > my-qwen.json
.venv/bin/python scripts/compare_mlx.py --model qwen3 > my-qwen3.json
```

Pass `--no-mlx` to run Silex only. Use `--binary` to supply a compiled executable from another location. A run stops if Silex token IDs drift between repeats or modes. Record power state and other GPU activity when sharing results. The supplied runs were sequential and do not control for thermals, frequency or background activity.
