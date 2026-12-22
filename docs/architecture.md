# How Silex generates a token

```mermaid
flowchart TD
    A["SafeTensors + tokenizer.json"] --> B["Validate shapes and map shards"]
    B --> C{"Matrix type"}
    C -->|float| D["Estimate Q4 error and pack Q4 or Q8"]
    C -->|MLX affine| E["Repack existing codes and group parameters"]
    D --> F["Packed projections"]
    E --> F
    F --> G["Specialize kernels for bit width and dimensions"]
    H["ChatML or raw text"] --> I["Token IDs"]
    I --> J["Restore matching INT8 KV pages"]
    J --> K["Run the remaining prompt"]
    G --> K
    K --> L["Greedy prediction"]
    L --> M["Stream committed tokens"]
    M --> N["Look up a suffix or run a draft model"]
    N --> O["Verify in a causal target batch"]
    O --> M
    M -->|finished| P["Save committed KV pages and prompt boundary"]
```

## Loading and precision

Use `--model <folder>` with trusted, immutable `config.json`, `tokenizer.json` and one or more `.safetensors` shards. The loader scans the directory for shards, validates headers and rejects duplicate tensor names. It maps the files read-only, hashes their contents and packs projections into owned storage. This costs a full read at startup. On upload, Metal separates each matrix into contiguous code words followed by the FP16 scale/bias pairs in the same shared buffer. The buffer takes exactly as many bytes as the original packed matrix. Silex releases the CPU copy after upload.

The CPU representation groups 64 weights. Each group starts with a little-endian FP16 scale and bias, then 32 or 64 bytes of low-bit-first codes. The reconstructed value is `scale * code + bias`. Effective storage is 4.5 or 8.5 bits per weight, including both group parameters. Normalization vectors, projection biases and the MoE router are evaluated in FP32.

For BF16, F16 and F32 input, `--precision mixed` estimates the squared Q4 reconstruction error divided by signal energy over up to 512 evenly spaced groups per matrix. Embeddings, output, K/V projections, the first and last blocks and matrices above 0.013 relative error use Q8. Other dense matrices use Q4. The threshold is an initial heuristic. It does not measure perplexity or activation sensitivity. `--precision q4` and `--precision q8` let you run fixed-width controls.

MLX affine tensors require a U32 weight matrix, separate scales and biases and group size 64. Width is inferred per matrix. The codes are preserved and group parameters are stored as FP16. `--precision` does not expand already packed weights. Inspect the result with `silex inspect --model smol`.

## Execution paths

| Selection | Work performed |
|---|---|
| `--backend auto` | Select Metal for a dense model on macOS with a Metal device. Otherwise use the CPU. |
| `--backend cpu` | Rust reference implementation with parallel packed dot products and causal INT8 attention. |
| `--backend metal` | Generate MSL entry points for each bit width, input width and tile size. The Apple driver compiles the library at load time. |
| `--backend metal-strict` | Use the v0.2 per-word FP32 reduction order even on wide Q4 models. |
| `--backend vulkan` | Build with `cargo build --release --features vulkan`. wgpu compiles a specialized WGSL projection on a Vulkan adapter. Requires a Vulkan driver and loader. |
| `--backend cuda` | Build with `cargo build --release --features cuda`. The CUDA driver and NVRTC must be available at runtime. CUDA execution has not been tested on hardware. |

### Metal decoding in v0.3

A single Q4 decode step assigns two output rows to each SIMD group for hidden widths below 2,048 and four rows for wider models. The rows share FP32 activation loads. Masking each nibble in place produces an integer with at most four significant bits and a maximum value of 61,440. Half precision represents these integers exactly. Scaling by the inverse power of two in FP32 puts each code back on the original scale.

On models with hidden width at least 2,048 and divisible by 512, aligned Q4 projections can consume two packed words per lane. The 16 values share a scale `s` and a bias `b` within one 64-weight group. For each input slice `x` the kernel evaluates `s × sum(x × code) + b × sum(x)`. The activation sum and inverse shifts are shared across rows. The kernel requires input widths divisible by 512 and complete row groups. It uses FP32 arithmetic with fast math disabled, and preserves the weight codes, scale and bias storage and INT8 KV format.

Changing the order of the FP32 operations can change rounding, subsequent KV values and the winning token. Choose `--backend metal-strict` to dequantize each word before the dot product, as in v0.2. Unaligned Q4 matrices and small models retain this order automatically. Q8 uses separate projections. Metal prefix keys include a v0.3 revision and the selected backend so old pages and strict pages cannot seed a fast run.

- One dispatch writes the Q, K and V projections. Qwen2 biases are applied to the corresponding rows. Per-head normalization, rotary positions and INT8 KV storage follow.
- Another dispatch computes both feed-forward branches and applies SiLU and multiplication in registers. A Q4 layer saves three dispatches, or 108 per generated token on the 36-layer Qwen3 4B preset. A mixed Q4/Q8 group uses independent projections.
- RMS normalization stages vectors in threadgroup memory up to width 4,096. A single SIMD group sums the squares in the original order, then the whole threadgroup writes the normalized result. Wider layers bypass staging.
- Attention divides the sequence among eight SIMD groups per query head and merges the partial online softmax sums.

With `--speculate 0`, Silex queues at most two successive commands on one serial Metal queue. The embedding kernel reads the previous step’s 128 winning score/ID pairs and selects the highest score, resolving ties by the lowest ID. The CPU reads the same pairs to stream text while the GPU evaluates the next position. Each token depends on the actual preceding prediction. Two alternating buffers prevent the GPU from overwriting the CPU’s current results. Cancellation or EOS drains any queued work before releasing the session. A final unused pass can count toward `decode_passes` but never contributes a token or a reusable cache entry.

### Prompt processing and verification

Metal encodes up to 32 positions in one command buffer. Full pages before the last prompt chunk skip the vocabulary projection. For Q4, each SIMD group handles 32 positions and eight output rows. A 64-float scratchpad per group identifies how Metal assigns 8 × 8 matrix elements to lanes. The kernel then decodes tiles into registers and accumulates four 8 × 8 products in FP32. The four groups use 1 KiB of threadgroup memory in total. Q8 keeps the staged 32 × 64 weight tile.

For the last chunk, a Q4 kernel shares each pair of output rows across four positions. The final vocabulary projection reads only the last position. The prompt path keeps the per-word reduction even when a cache hit leaves just one token. Speculative verification instead uses the same reduction as generation, with two positions per tile on the aligned Q4 path. Incomplete row groups use guarded projections.

The Metal tests compare projections with unpacked weights and check every logit and KV byte across batched and individual steps on small fixtures. A [separate checkpoint test](../benchmarks/v0.3/README.md#quality-checks) measures next-token loss on identical histories.

### Other devices

Vulkan and CUDA keep dense weights on the device but transfer activations for every projection. They share the CPU attention and normalization code. They are experimental correctness paths with significant transfer overhead. The default executable omits both optional dependencies.

## Prefix reuse

The active KV buffer is contiguous and capped at 2 GiB. Each token occupies `2 × layers × KV heads × (head dimension + 4)` bytes. Every K and V head has its own FP32 scale and signed INT8 data. Reusable pages are separate copies in an in-memory LRU and a bounded directory on disk.

For a 46-token prompt the reusable split is **32 + 13 + 1**. Silex saves the 32-token page, then saves 13 more KV entries under the hash of the first 45 tokens. The final token runs again on the next request to obtain the logits. Full pages from the generated answer are saved independently, so a later conversation turn can reuse them. A different suffix falls back to the last matching page. No completion text is memoized.

Keys incorporate a format revision, checkpoint contents, configuration, precision policy, backend and all preceding token IDs. Disk pages are written through temporary files and checked by length and BLAKE3 digest. A missing or corrupt page ends the reusable prefix. The disk budget is enforced by trimming older files after writes. The OS may keep file reads in its own RAM cache.

| Option | Default | Scope |
|---|---:|---|
| `--context` | 4096 | Active tokens including requested output, capped by model capacity |
| `--ram-mib` | 64 | Additional reusable prefix pages in RAM |
| `--disk-mib` | 256 | Directory for persistent prefix pages |
| `--speculate` | 4 | Maximum proposed IDs per pass, 0 to disable and 31 maximum |

`SILEX_HOME` overrides the cache root. The default on macOS is `~/Library/Caches/silex`. On Linux it is usually `~/.cache/silex`. The `models` folder holds checkpoints, and `prefix-v1` contains unencrypted KV data. Treat that directory as sensitive. Disabling disk reuse leaves existing files in place. To clear old pages, stop the server and remove only the `prefix-v1` folder.

## Speculation and routing

The macOS launcher selects classic decoding. In the CLI, the default proposer finds the longest repeated suffix of two to eight tokens and suggests its continuation. `--draft <folder>` replaces lookup with a second session and requires an identical tokenizer file and matching vocabulary size. Draft generation is sequential. To test the protocol with a shared tokenizer, try `silex run "Tell a story" --model smol --draft smol`. This checks the draft protocol and usually increases latency.

The target evaluates the outstanding token and proposed continuation with a causal mask. Matching greedy IDs and the target correction are committed. After rejection, tentative slots beyond the accepted prefix are overwritten before reuse. The proposal window shrinks after a complete miss and grows after a full match. Only committed KV can reach persistent storage. The CPU path processes a verification batch sequentially. A low acceptance rate can cost more time than it saves.

The CPU Qwen3-MoE path expects individually named `mlp.experts.<index>.{gate,up,down}_proj` weights. The router selects top-k peers. Rayon evaluates them concurrently and reduces in routing order. The top expert ID is a prediction for the next layer, whose bank starts loading it in the background. A per-layer LRU holds up to twice k packed experts, plus any in-flight operations. Floating expert matrices default to Q4 unless Q8 is forced. The reported static matrix byte count excludes these dynamic banks. Only a tiny synthetic checkpoint has been validated.

## Boundaries

The tested layouts use SiLU, full causal attention, unscaled split-half RoPE, head dimensions 64, 128 or 256, and projection widths divisible by 64. General Llama chat templates, mixed dense/sparse stacks, fused expert files, sliding windows, RoPE scaling and hybrid recurrent architectures are outside the current loader. Use `run --raw` for preformatted input. The chat requires ChatML markers. Only load checkpoints whose provenance you trust and keep files immutable while the process runs.

The next useful experiments are longer-context prompt benchmarks, activation-based precision calibration, a native NVIDIA validation run and expert hit-rate measurements on a real sparse checkpoint.
