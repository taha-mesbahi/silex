# Silex 0.2.0 · classic Metal decoding

We measured the time from the first predicted token to the last, with one active sequence, no draft, no prompt lookup and no prefix reuse. The table shows medians in tokens per second. Each workload links to the full input, generated IDs, individual timings, version numbers and hashes.

| Checkpoint and task | Prompt / output tokens | Runs per engine | Silex 0.1 | Silex 0.2 | MLX-LM | Change from 0.1 |
|---|---:|---:|---:|---:|---:|---:|
| [Qwen3 4B · rainbow](m5-pro-qwen3.json) | 46 / 96 | 8 | 39.9 | 54.0 | **59.5** | +35.2% |
| [Qwen3 4B · Python edit](m5-pro-edit.json) | 135 / 87 | 6 | 44.2 | 53.7 | **56.1** | +21.4% |
| [Qwen3 4B · explanation in French](m5-pro-french.json) | 72 / 128 | 6 | 42.2 | 50.8 | **54.1** | +20.5% |
| [Qwen2.5 0.5B · rainbow](m5-pro-qwen.json) | 46 / 96 | 8 | 272.3 | **457.3** | 300.9 | +68.0% |

On the 4B checkpoint, v0.2 trailed MLX-LM by 4.2% to 9.3% in median decode speed. On the smaller checkpoint, v0.2 led by 52.0%. The smaller model showed particularly large swings. MLX-LM ranged from 245.5 to 524.3 tokens/s, with block medians of 515.4 and 290.8. Silex v0.2 ranged from 290.6 to 564.0. These measurements do not establish a general ranking.

## Waiting for a reply

Time to first token (TTFT) and total request time in milliseconds, each summarized independently. A smaller value means a shorter wait.

| Task | TTFT 0.1 | TTFT 0.2 | TTFT MLX-LM | Total 0.1 | Total 0.2 | Total MLX-LM |
|---|---:|---:|---:|---:|---:|---:|
| 4B · rainbow | 324.9 | 307.3 | 98.8 | 2,705 | 2,077 | 1,707 |
| 4B · Python edit | 610.7 | 630.7 | 209.7 | 2,585 | 2,301 | 1,786 |
| 4B · French | 377.7 | 394.9 | 165.3 | 3,391 | 2,904 | 2,521 |
| 0.5B · rainbow | 37.7 | 29.3 | 11.5 | 390 | 240 | 331 |

MLX-LM returned the first token sooner in every comparison. The new decode kernels shortened total time against v0.1 in all four cases. First-token latency increased against v0.1 on the two longer prompts.

## Output checks

Silex 0.1 and 0.2 produced the same 407 token IDs across the four workloads, counting each workload once. The [ten additional checks](greedy-checks.json) matched all 289 IDs, decoded text and stop reasons across Qwen3, Qwen2.5 and SmolLM2, including Q4, Q8 and mixed packing on SmolLM2. This tests preservation of existing behavior. An identical answer may still be wrong.

On synthetic models the Metal tests check decoded projections against unpacked FP32, compare every logit and KV byte across the single-token and batched paths, and compare the queued greedy loop with synchronous execution after cancellation. These tests cover bias, Q/K normalization, mixed weights and an odd-sized vocabulary.

MLX-LM produced the same 87 IDs on the Python edit and the same 128 IDs in French. The rainbow outputs diverged after 26 tokens on Qwen3 and at the first token on Qwen2.5. Both runtimes used the same weight files. Their arithmetic and KV storage differ. We did not measure perplexity or general task accuracy.

## Method

- Apple M5 Pro, 48 GiB, macOS 27.2.1, AC power and `pmset` power mode 1 at the start and end of each block. No system settings were changed. Other activity, clock speeds and thermal state were uncontrolled.
- Silex release binaries, MLX 0.33.0 and MLX-LM 0.32.2. The comparison uses the local MLX-LM Python streaming interface and the Silex CLI. Neither oMLX nor Herbert was run.
- Each block starts with a fresh model load and one excluded warmup. We ran 0.1, 0.2, MLX-LM, then reversed that order. Each block contains four measured samples for the rainbow prompt or three for the other prompts. Reported medians pool all measured samples. Percentages use unrounded timings.
- Both runtimes use greedy decoding on the same raw ChatML prompt. The harness checks the MLX tokenizer against the local tokenizer file and checks token counts from Silex. Silex runs with `--speculate 0 --ram-mib 0 --disk-mib 0` and no `--reuse`. Both retain the active sequence's KV state.
- Loading, compilation, input tokenization and HTTP are outside the timed interval. TTFT starts with the tokenized prompt and ends at the first prediction inside Silex or the first streamed response in MLX-LM. Decode speed divides output count minus one by the elapsed time between the first and last emitted tokens. Total time also includes stopping and draining the queue. Host overheads differ.
- The Python edit ends on EOS before its cap of 160 tokens. The other cases reach their caps. The rainbow and edit prompts were used during development. The French prompt was added to check another workload. The [v0.1 experiments](../README.md) were collected separately under different conditions, so the baseline here was measured again.

## Reproduce

From the repository root on Apple Silicon, use Python 3.11 or newer for the comparator. Set `OLD` to a separate copy of the previous release executable. Omit `--baseline "$OLD"` to compare only the current Silex binary and MLX-LM.

```sh
cargo build --release --locked
target/release/silex pull qwen3
target/release/silex pull qwen
target/release/silex pull smol
python3 -m venv .venv
.venv/bin/python -m pip install mlx==0.33.0 mlx-lm==0.32.2
OLD=/path/to/silex-0.1.0
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --runs 4 > my-qwen3.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --runs 4 --model qwen > my-qwen.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case edit > my-qwen3-edit.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case french > my-qwen3-french.json
.venv/bin/python scripts/verify_greedy.py --baseline "$OLD" > my-qwen-checks.json
```

Pass `--binary` to test a specific build and `--pairs 2` to repeat the full forward and reverse sequence. Progress goes to standard error. The JSON report goes to standard output. The benchmark exits with an error on inconsistent greedy IDs across runs or different IDs between Silex versions.
