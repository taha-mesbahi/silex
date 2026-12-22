# Silex 0.3.0 · classic Metal generation

We ran Qwen3 4B Instruct 2507 on one Apple M5 Pro with 48 GiB of unified memory. Each engine read the same affine 4-bit checkpoint and generated one response at a time. We disabled speculation, draft models and prefix reuse. The timings start with a loaded model and tokenized input.

## Decode speed

Median tokens per second **after the first token**. Each row links to the prompt, token IDs, individual timings, power readings and binary and model hashes.

| Workload | Prompt / output tokens | Runs per engine | Silex 0.2 | Silex 0.3 | MLX-LM | 0.3 vs 0.2 | 0.3 vs MLX-LM |
|---|---:|---:|---:|---:|---:|---:|---:|
| [4B · rainbow](m5-pro-qwen3.json) | 46 / 96 | 8 | 49.7 | **58.7** | 53.2 | +18.2% | +10.3% |
| [4B · Python edit](m5-pro-edit.json) | 135 / 87 | 6 | 58.7 | **63.0** | 55.8 | +7.2% | +12.8% |
| [4B · French explanation](m5-pro-french.json) | 72 / 128 | 6 | 51.5 | **59.6** | 54.7 | +15.6% | +8.9% |
| [4B · workshop guide](m5-pro-workshop.json) | 117 / 256 | 6 | 49.5 | **54.5** | 53.8 | +10.1% | +1.3% |
| [Qwen2.5 0.5B · rainbow](m5-pro-qwen.json) | 46 / 96 | 8 | 437.9 | **438.9** | 236.6 | +0.2% | +85.5% |

These medians describe one machine in one power mode. The individual measurements overlap. For example, on the 4B rainbow prompt Silex 0.3 ranged from 55.0 to 59.9 tokens/s and MLX-LM from 43.3 to 59.2. The smaller model was particularly variable, with MLX-LM ranging from 217.8 to 509.6 tokens/s. Its Silex 0.3 decode path retains the earlier arithmetic.

## Time to first token and total latency

Values are independent medians in milliseconds. A smaller value means a shorter wait.

| Workload | First 0.2 | First 0.3 | First MLX-LM | Total 0.2 | Total 0.3 | Total MLX-LM |
|---|---:|---:|---:|---:|---:|---:|
| 4B · rainbow | 330.9 | 275.0 | 106.8 | 2,223 | 1,896 | 1,904 |
| 4B · Python edit | 588.3 | 499.2 | 207.5 | 2,106 | 1,911 | 1,785 |
| 4B · French explanation | 391.9 | 320.2 | 155.8 | 2,863 | 2,459 | 2,489 |
| 4B · workshop guide | 602.6 | 499.6 | 179.4 | 5,755 | 5,176 | 4,936 |
| 0.5B · rainbow | 29.4 | 19.6 | 18.3 | 246 | 241 | 419 |

MLX-LM produced the first token sooner in every workload. On the three previously published 4B prompts Silex cut the wait by 15.1–18.3% against the remeasured 0.2 baseline. Silex 0.3 and MLX-LM finished within 1.3% of each other for the rainbow and lock explanations. MLX-LM finished the Python edit 126 ms sooner.

On the longer workshop guide, Silex cut first-token time by 17.1% relative to 0.2. The 1.3% throughput lead over MLX-LM did not offset its longer wait for the first token. MLX-LM finished 240 ms sooner. Both generated 256 tokens, with different continuations.

## Quality checks

The [ten extra greedy checks](greedy-checks.json) compared token IDs, decoded text and stop reasons across Qwen3, Qwen2.5 and SmolLM2, with mixed, Q4 and Q8 packing on SmolLM2. All 289 IDs matched Silex 0.2. The four returning performance cases also matched all 407 IDs, counting each case once.

**One new prompt changed.** The 256-token workshop guide was added after the kernels were selected. On this prompt, all three engines shared 134 generated tokens, then selected three different tokens. The default Silex run therefore failed the exact-match check against 0.2 on this case. We kept it in the table. The timing samples are stable in their output IDs within each engine.

In a [replay to the first difference](workshop-split.json), token 549 scored 21.48% and token 11 scored 21.33% under the default kernel. Strict Metal gave token 11 the lead at 22.15%. The total variation distance over the vocabulary at that step was 0.01186. This one change led to different continuations. We retained the kernel from the initial run after testing alternative reductions, including keeping the previous order just in attention.

The [strict path](strict-checks.json) matched all 952 IDs, texts and finish reasons in 15 cases against 0.2. For reproducibility with the old arithmetic, use `silex run "Your prompt" --model qwen3 --backend metal-strict --speculate 0`.

In a [separate workshop run with strict Metal](m5-pro-workshop-strict.json), median decode speeds were 47.8 tokens/s for 0.3 strict, 48.5 for 0.2 and 48.1 for MLX-LM. First-token times were 526, 647 and 195 ms respectively. This additional comparison used two measured samples per block, four per engine. The MLX-LM and 0.2 controls also changed between sessions, so these numbers cannot isolate the cost of strict mode.

Silex and MLX-LM returned the same 87 IDs for the Python edit and the same 128 for the French explanation. Their rainbow outputs shared 26 tokens on Qwen3 and none on Qwen2.5. Storage of the KV cache and floating-point operations differ across the two runtimes.

**How sensitive is the new arithmetic?** The [teacher-forced comparison](teacher-forced.json) scores the next token in four short texts using the same ground-truth history at every position. It compares default Metal to `metal-strict` in 0.3. Both modes use the same Q4 weights and INT8 KV storage. Each text starts from position zero. Silex ran a single decode step per input token, with no chat template. We computed the log probability of the next token from all vocabulary logits using FP64 log-sum-exp on the host.

| Qwen3 4B · 325 next-token predictions | Strict | Default |
|---|---:|---:|
| Perplexity over all positions | 5.4740 | 5.4712 |
| Same most likely token as strict | 325 | 322 |

Mean negative log likelihood changed by −0.000515 nats per token. The result varied by text. Three top choices differed on these fixed histories. Small rounding differences can change later generation, so choose `--backend metal-strict` for the previous reduction order. This small regression set does not establish general task accuracy or a quality improvement.

The synthetic Metal tests compare Q4 and Q8 projections with unpacked weights, including a 2,560-wide input. They check logits and attention state byte for byte between batched verification and single steps, including an odd verification length, a partial row group, mixed weights, a cached prompt tail and a cancelled stream.

## Method

- Apple M5 Pro, 48 GiB, macOS 27.2.1. AC power with `pmset` power mode 1 at the start and end of all blocks. Background activity, clock speeds and thermal state were uncontrolled.
- Silex 0.2.0 and 0.3.0 release executables, MLX 0.33.0 and MLX-LM 0.32.2. MLX-LM uses its local Python streaming interface. Silex uses its CLI. Neither oMLX nor Herbert was run.
- Each workload runs 0.2, 0.3 and MLX-LM, then the same engines in reverse order. Every block starts with a fresh model load and one excluded warmup. Medians pool the measured samples from both blocks. Percentages use unrounded values. The previous [0.2 measurements](../v0.2/README.md) took place separately.
- Both runtimes use greedy decoding with the same raw ChatML prompt. The comparator checks MLX-LM input IDs against the checkpoint tokenizer and Silex prompt lengths against the same encoding. Silex runs with `--speculate 0 --ram-mib 0 --disk-mib 0` and no `--reuse`. Both runtimes keep the active sequence's KV state.
- Loading, shader compilation, tokenization and HTTP are outside the timed interval. Time to first token ends at the first prediction inside Silex or the first streamed response in MLX-LM. Decode speed divides the remaining output token count by the elapsed time between the first and last emitted tokens. Total time includes stopping and draining the queue. Host overheads differ.
- The edit stops on EOS before its 160-token cap. The other cases reach their caps. The workshop prompt was the only new performance case in this release.

## Reproduce

From the source tree on Apple Silicon, use Python 3.11 or newer. Point `OLD` to a separate copy of the previous release. Drop the baseline argument to compare only the current executable and MLX-LM.

```sh
cargo build --release --locked
target/release/silex pull qwen3
target/release/silex pull qwen
target/release/silex pull smol
python3 -m venv .venv
.venv/bin/python -m pip install mlx==0.33.0 mlx-lm==0.32.2
OLD=/path/to/silex-0.2.0
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --runs 4 > my-qwen3.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case edit > my-qwen3-edit.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case french > my-qwen3-french.json
.venv/bin/python scripts/classic_bench.py --case workshop > my-qwen3-workshop.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case workshop --backend metal-strict --runs 2 > my-qwen3-strict.json
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --model qwen --runs 4 > my-qwen.json
.venv/bin/python scripts/verify_greedy.py --baseline "$OLD" > my-qwen-checks.json
.venv/bin/python scripts/verify_greedy.py --baseline "$OLD" --backend metal-strict --include-benchmarks > my-qwen-strict-checks.json
cargo test --release --locked --all-features apple::quality -- --ignored --nocapture --test-threads=1
```

To reproduce the three-engine workshop comparison including the failed exact-match check, run the following command separately. The script writes the JSON before exiting with status 1 when the Silex IDs diverge.

```sh
.venv/bin/python scripts/classic_bench.py --baseline "$OLD" --case workshop > my-qwen3-workshop-baseline.json
```

The optional checkpoint tests print JSON after `SILEX_QUALITY` and `SILEX_DIAGNOSTIC`. The first loads two copies of the 4B preset. The second replays the saved 0.2 and 0.3 prefixes from this directory. The fixture checks at least 99% agreement and an absolute mean loss change of at most 0.001 nat. The comparator stores the selected candidate under `results.metal` and records its actual mode in `engine.backend`. It accepts `--binary` for a specific build and `--pairs 2` to repeat the whole cycle. It exits with an error on inconsistent greedy IDs across runs or different IDs between Silex versions.
