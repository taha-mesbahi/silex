# Silex 0.4 · memory and latency on the M5 Pro

Silex 0.4 runs five real Qwen3 checkpoints, from 4B to 32B, and lets you choose how much memory they use. On the 30B-A3B mixture of experts, a smaller expert cache cut the process footprint from **16.28 to 6.19 GiB** with the same output. Generation fell from 113 to 27 tokens/s.

## Memory budgets

The prompt asks for the eight planets in order. Every engine answered correctly. Each value is the median of three runs after one warmup. All Silex rows of a model produced the same token IDs.

| Model | Placement | Footprint | First token | Tokens/s | Total |
|---|---|---:|---:|---:|---:|
| [4B](planets-4.json) | Silex 0.3 | 3.07 GiB | 78 ms | 102.7 | 254 ms |
| | 0.4 resident | 2.31 GiB | 177 ms | 73.6 | 483 ms |
| | 0.4, 22 layers streamed | 1.25 GiB | 410 ms | 7.9 | 2,564 ms |
| | MLX-LM | | 69 ms | 75.7 | 328 ms |
| [8B](planets-8.json) | Silex 0.3 | 5.95 GiB | 420 ms | 29.8 | 1,027 ms |
| | 0.4 resident | 4.49 GiB | 402 ms | 35.3 | 943 ms |
| | MLX-LM | | 148 ms | 29.3 | 774 ms |
| [14B](planets-14.json) | Silex 0.3 | 10.20 GiB | 681 ms | 17.2 | 1,864 ms |
| | 0.4 resident | 7.95 GiB | 670 ms | 18.1 | 1,798 ms |
| | 0.4, 7 layers streamed | 7.09 GiB | 803 ms | 6.0 | 4,003 ms |
| | MLX-LM | | 296 ms | 15.8 | 1,518 ms |
| [32B](planets-32.json) | 0.4 resident | 17.42 GiB | 1,850 ms | 6.9 | 4,446 ms |
| | 0.4, 13 layers streamed | 14.61 GiB | 1,994 ms | 2.1 | 10,036 ms |
| | MLX-LM | | 638 ms | 6.5 | 3,229 ms |
| [30B-A3B](planets-moe.json) | 0.4 resident | 16.28 GiB | 124 ms | 113.1 | 284 ms |
| | 0.4, 43 of 128 experts per layer | 6.19 GiB | 972 ms | 27.4 | 1,602 ms |
| | MLX-LM | | 149 ms | 59.3 | 518 ms |

An immediate repeat of the 4B prompt returned its saved first token in less than 0.1 ms.

## Longer replies

| Workload | Engine | First token | Tokens/s | Total |
|---|---|---:|---:|---:|
| [30B-A3B workshop guide, 256 tokens](workshop-moe.json) | 0.4 resident | 975 ms | 41.5 | 7.0 s |
| | 0.4, 43 of 128 experts | 8,579 ms | 12.3 | 29.3 s |
| | MLX-LM | 1,390 ms | 22.0 | 13.0 s |
| [4B Python edit, 87 tokens](classic-edit.json) | Silex 0.3 | 723 ms | 56.1 | 2.35 s |
| | 0.4 resident | 587 ms | 53.7 | 2.38 s |
| | MLX-LM | 216 ms | 49.8 | 2.04 s |
| [4B rainbow, 96 tokens](classic-rainbow.json) | Silex 0.3 | 273 ms | 52.0 | 2.09 s |
| | 0.4 resident | 283 ms | 53.0 | 2.06 s |
| | MLX-LM | 133 ms | 42.5 | 2.51 s |

MLX-LM wrote different text on the workshop guide and the rainbow prompt.

## Read these numbers with care

- **The 4B planets row is slower in 0.4 than in 0.3.** Its three samples range from 100 to 234 ms, so noise explains part of the gap. We did not isolate the rest.
- All runs used `pmset` power mode 1, which lowers clock speeds. The two 4B workloads with longer replies ran on battery. The 0.5 runs used power mode 2.
- The files were recorded over several hours with uncontrolled background activity. Compare engines inside one row group only.
- Streaming layers reads weights from the SSD or the file cache on every token. It makes a model fit. It does not make it fast.
- MLX-LM memory was not recorded with the same tool, so the table leaves it empty.
- Loading, shader compilation and tokenization are excluded.

## Quality checks

The Silex token IDs matched the resident run for every budget, and matched 0.3 wherever 0.3 ran. The extended greedy checks, the teacher-forced comparison and the prefill test planned for this release were not run on real checkpoints. The offline tests in the repository cover both memory modes on small models.

The measured executables have the SHA-256 digests recorded in each file.
