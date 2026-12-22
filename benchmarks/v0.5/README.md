# Silex 0.5 · time to first token on the M5 Pro

Silex 0.5 reads prompts **1.9 to 2.8 times faster** than 0.4 on an Apple M5 Pro. Decode speed is unchanged. MLX-LM still returns the first token sooner on prompts of 128 tokens and more.

These runs use **synthetic checkpoints**: random Q4 weights with the exact tensor shapes of Qwen3 4B and 8B. The arithmetic and memory traffic match the real models. The generated text has no meaning, so this report says nothing about answer quality. No model was downloaded. The [0.4 report](../v0.4/README.md) covers real checkpoints.

## Time to first token

Median milliseconds from tokenized input to first token. Each row pools four samples for the 4B shape and two for the 8B shape.

| Shape | Prompt tokens | Silex 0.4 | Silex 0.5 | Speedup | MLX-LM |
|---|---:|---:|---:|---:|---:|
| [Qwen3 4B](prompt-4b.json) | 32 | 92.6 | **41.7** | 2.2× | 38.8 |
| | 128 | 239.6 | **111.6** | 2.1× | 66.0 |
| | 512 | 892.8 | **470.3** | 1.9× | 194.4 |
| | 2,000 | 4,148.1 | **2,089.3** | 2.0× | 743.3 |
| [Qwen3 8B](prompt-8b.json) | 32 | 183.4 | **65.7** | 2.8× | 68.6 |
| | 128 | 462.2 | **210.7** | 2.2× | 113.3 |
| | 512 | 1,635.1 | **842.4** | 1.9× | 340.6 |

Decode speed stayed within the noise of the session. On the 4B shape with a 32-token prompt, the medians were 106.4 tokens/s for 0.4, 108.1 for 0.5 and 103.6 for MLX-LM.

## Where the time went

| Change | Effect |
|---|---|
| Matrix units | The M5 GPU has dedicated units for 16-bit matrix products. Q4 prompt projections now run on them. |
| Queued pages | 0.4 waited for each 64-token page before sending the next one, and the GPU slowed down in between. 0.5 keeps two pages in the queue. |
| Attention | On a 2,000-token prompt, attention took about half of the time. It now reads 64 cached positions at once. |

## Why MLX-LM is still faster on long prompts

The matrix units accept 16-bit activations. MLX-LM rounds activations to FP16 and multiplies once. Silex splits each FP32 activation into two FP16 parts and multiplies twice, which keeps about 22 significant bits.

We measured both choices on one 2,560 × 2,560 Q4 matrix and 64 positions, against FP64:

| Kernel | Time | Relative error |
|---|---:|---:|
| Silex 0.4, FP32 on the SIMD units | 0.160 ms | 9.4e-7 |
| Silex 0.5, two FP16 parts | 0.093 ms | 1.9e-7 |
| One FP16 part, decoded weights | 0.079 ms | 2.8e-4 |
| One FP16 part, packed weights | 0.055 ms | 4.0e-4 |

The split is both faster and more precise than the previous kernel. A single FP16 part would save more time and lose about three decimal digits. We did not measure whether that loss changes answers on a real model, so Silex keeps the precise path.

## Output checks

- On the M5 path, a prompt gives the same cache bytes and the same first token for every page size, tile size and resume position. A test compares them byte for byte. The older SIMD tiles only guarantee this at page boundaries. Elsewhere the last FP32 bit can differ.
- Silex 0.5 produced the same 16 token IDs as 0.4 in five of the seven cases. The other two shared 13 and 12 tokens. Random weights give almost equal scores to many tokens, so tiny rounding differences can decide the winner. MLX-LM matched all 16 IDs of 0.4 in two cases.
- On a small random model with a 150-token prompt, one INT8 cache value out of 79,200 moved by one step compared with `metal-strict`. The two other fixtures had no moved value and a logit error below 1e-6.
- At each start, Silex compares the new kernels with FP64 and with the FP32 attention kernel. If a check fails, or on an older GPU, it uses the 0.4 kernels. Those are checked in the same way and have a plain fallback. `GET /health` reports the choice as `prompt_kernel`: `neural`, `simd` or `basic`.

`--backend metal-strict` never uses the matrix units.

## Limits

- One machine: Apple M5 Pro, 48 GiB, macOS 27.2, AC power, `pmset` power mode 2. Other work was running, with a load average between 7 and 13. The engines were interleaved so that this load affects all of them.
- The [0.3](../v0.3/README.md) and [0.4](../v0.4/README.md) reports used power mode 1, which lowers clock speeds. Do not compare their times with these.
- Real 4B, 8B, 14B, 32B and 30B-A3B checkpoints have **not** been run with 0.5. Answer quality with real weights still needs the checks from the 0.3 report.
- M1 to M4 GPUs have no matrix units. They benefit from queued pages only, and we have not run or measured Silex on them. The startup check covers their kernels, and the tests run them on the M5 too.
- GitHub's virtual Macs report an Apple5 GPU. It returned unstable numbers with the 8 by 8 SIMD tiles, which need Apple7. Silex now refuses the tiles there and uses the basic kernels, which passed every test. The FP64 check alone caught this GPU in 40 runs out of 40, and never rejected the M5.

## Reproduce

The script needs Python 3.11 or newer, NumPy, and MLX-LM for the comparison. The 4B shape takes 2.1 GiB of disk space.

```sh
cargo build --release --locked
python3 -m venv .venv
.venv/bin/python -m pip install numpy mlx==0.33.0 mlx-lm==0.32.2
.venv/bin/python scripts/synthetic.py /tmp/silex-4b --shape 4b
.venv/bin/python scripts/prompt_bench.py /tmp/silex-4b --build silex=target/release/silex --mlx
rm -r /tmp/silex-4b
```
