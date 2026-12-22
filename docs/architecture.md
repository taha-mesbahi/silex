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
    K --> L["Greedy or sampled prediction"]
    L --> M["Stream committed tokens"]
    M --> N["Look up a suffix or run a draft model"]
    N --> O["Verify in a causal target batch"]
    O --> M
    M -->|finished| P["Save committed KV pages and prompt boundary"]
```

## Loading and precision

Use `--model <folder>` with trusted, immutable `config.json`, `tokenizer.json` and one or more `.safetensors` shards. The loader maps shards read-only, checks the tensor directory for duplicates and validates tensor shapes. Keep the files unchanged until the session closes. Persistent prefix storage requires a full checkpoint fingerprint. Silex hashes the files through a bounded reader when disk reuse is enabled. With `--disk-mib 0`, a session can skip this pass because its prefix state is local to the process.

The CPU backend packs rows into owned storage. Metal reads the original MLX codes straight into the target shared buffer with positional reads and converts group parameters into an adjacent FP16 scale/bias section. Floating-point inputs are packed directly into the same layout. This removes the intermediate CPU copy of the complete packed model. The disk-backed sources of streamed matrices stay available for subsequent passes.

The CPU representation groups 64 weights. Each group starts with a little-endian FP16 scale and bias, then 32 or 64 bytes of low-bit-first codes. The reconstructed value is `scale * code + bias`. Effective storage is 4.5 or 8.5 bits per weight, including both group parameters. Normalization vectors, projection biases and the MoE router are evaluated in FP32.

For BF16, F16 and F32 input, `--precision mixed` estimates the squared Q4 reconstruction error divided by signal energy over up to 512 evenly spaced groups per matrix. Embeddings, output, K/V projections, the first and last blocks and matrices above 0.013 relative error use Q8. Other dense matrices use Q4. The threshold is an initial heuristic. It does not measure perplexity or activation sensitivity. `--precision q4` and `--precision q8` let you run fixed-width controls.

MLX affine tensors require a U32 weight matrix, separate scales and biases and group size 64. Width is inferred per matrix. The codes are preserved and group parameters are stored as FP16. `--precision` does not expand already packed weights. Inspect the result with `silex inspect --model smol`.

## Memory planning in v0.4

`silex fit` lists the bundled presets without downloading them. `silex fit qwen3-32b --context 8192 --json` returns the plan for one model. For installed checkpoints Silex inspects the actual tensor layouts, reads the small vectors, and samples floating-point matrices under the mixed policy. It skips model hashing, full packing and shader compilation. The download rows for missing presets are rough estimates based on shard size and configured context. Floating-point source files such as SmolLM2 may shrink substantially during packing.

The automatic budget is a snapshot at load time. On macOS, Silex adds free and file-backed pages reported by `vm_stat`. Linux uses `MemAvailable`. It subtracts a reserve of 1/32 of physical RAM, clamped to 256 MiB–2 GiB, leaves at least half the available estimate usable and caps the result at 80% of physical memory. If detection fails, it assumes 4 GiB total and 2 GiB available. `--memory-mib` overrides the estimate up to the physical cap. Leave headroom for other applications.

The target includes static matrices, estimated scratch space, an allowance of 128 MiB, active KV, expert storage, and reusable RAM pages. Reusable pages shrink first. Silex keeps the selected precision, context and expert count per token. A draft model draws on the remaining budget. If even the minimum plan exceeds the target, loading fails with a diagnostic. `max_context` is an upper bound allowing the smallest feasible weight plan. It includes the output length.

| Plan | How Silex runs it |
|---|---|
| `resident` | All packed weights fit. On Metal each forward pass can use a single command buffer. |
| `streamed` | Keep the embedding, output and the largest fitting prefix of dense layers. Cycle the suffix through two layer slots. A completion fence protects each slot before reuse. Darwin read-ahead hints request the next layer while the CPU fills the current slot and Metal processes its predecessor. |
| `expert-cache` | Keep static weights resident. On Metal each MoE layer owns a fixed number of recently used expert slots. CPU uses its existing lazy expert manager. |
| `blocked` | The current device, memory target or KV limit prevents the requested context. |

The target is an allocation estimate. macOS controls actual memory use. It excludes reclaimable file mappings, other programs and unpredictable driver overhead. In particular, maximum RSS can include file pages, while Metal allocations may appear in the process footprint separately. The [v0.4 measurements](../benchmarks/v0.4/README.md) report both. A streamed dense layer is read on every pass and can dominate decode time. File cache hits need no physical SSD read. Silex writes no additional weight cache.

## Execution paths

| Selection | Work performed |
|---|---|
| `--backend auto` | Select Metal on a Mac with a compatible dense or sparse model and a Metal device. Otherwise use the CPU. |
| `--backend cpu` | Rust reference implementation with parallel packed dot products and causal INT8 attention. |
| `--backend metal` | Generate MSL entry points for each bit width, input width and tile size. The Apple driver compiles the library at load time. |
| `--backend metal-strict` | Use the v0.2 per-word FP32 reduction order even on wide Q4 models. |
| `--backend vulkan` | Build with `cargo build --release --features vulkan`. wgpu compiles a specialized WGSL projection on a Vulkan adapter. Requires a Vulkan driver and loader. |
| `--backend cuda` | Build with `cargo build --release --features cuda`. The CUDA driver and NVRTC must be available at runtime. CUDA execution has not been tested on hardware. |

### Metal decoding in v0.4

A single Q4 decode step assigns two output rows to each SIMD group for hidden widths below 2,048 and four rows for wider models. The rows share FP32 activation loads. Masking each nibble in place produces an integer with at most four significant bits and a maximum value of 61,440. Half precision represents these integers exactly. Scaling by the inverse power of two in FP32 puts each code back on the original scale.

On models with hidden width at least 2,048 and divisible by 512, aligned Q4 projections can consume two packed words per lane. The 16 values share a scale `s` and a bias `b` within one 64-weight group. For each input slice `x` the kernel evaluates `s × sum(x × code) + b × sum(x)`. The activation sum and inverse shifts are shared across rows. The kernel requires input widths divisible by 512 and complete row groups. It uses FP32 arithmetic with fast math disabled, and preserves the weight codes, scale and bias storage and INT8 KV format.

Changing the order of the FP32 operations can change rounding, subsequent KV values and the winning token. Choose `--backend metal-strict` to dequantize each word before the dot product, as in v0.2. Unaligned Q4 matrices and small models retain this order automatically. Q8 uses separate projections. Metal prefix keys include a format revision and the selected backend so old pages and strict pages cannot seed a fast run.

- One dispatch writes the Q, K and V projections. Qwen2 biases are applied to the corresponding rows. Per-head normalization, rotary positions and INT8 KV storage follow.
- Another dispatch computes both feed-forward branches and applies SiLU and multiplication in registers. A Q4 layer saves three dispatches, or 108 per generated token on the 36-layer Qwen3 4B preset. A mixed Q4/Q8 group uses independent projections.
- RMS normalization stages vectors in threadgroup memory up to width 4,096. A single SIMD group sums the squares in the original order, then the whole threadgroup writes the normalized result. Wider layers bypass staging.
- Attention divides the sequence among eight SIMD groups per query head and merges the partial online softmax sums.

On a resident model with `--speculate 0`, Silex queues at most two successive commands on one serial Metal queue. The embedding kernel reads the previous step’s 128 winning score/ID pairs and selects the highest score, resolving ties by the lowest ID. The CPU reads the same pairs to stream text while the GPU evaluates the next position. Each token depends on the actual preceding prediction. Two alternating buffers prevent the GPU from overwriting the CPU’s current results. Cancellation or EOS drains any queued work before releasing the session. A final unused pass can count toward `decode_passes` but never contributes a token or a reusable cache entry.

### Prompt processing on M5 GPUs

Apple10 GPUs, starting with the M5, have matrix units next to their SIMD units. Metal 4 exposes them through `matmul2d`. They accept 16-bit activations. Rounding an FP32 activation to FP16 costs about three decimal digits, so Silex splits it:

```text
x = 2^e × (hi + lo / 2048)        hi and lo are FP16, e is shared by 64 inputs
row = s × 2^e × (Σ hi·code + Σ lo·code / 2048) + b × Σ x
```

The shared exponent prevents overflow. The two parts keep about 22 significant bits. The 4-bit codes are exact and stay packed: the units read them straight from the weight buffer. Scales, offsets and sums use FP32. One pass splits the activations, then every projection of that input reuses them.

Prompt attention works the same way for positions from 64 on. One SIMD group handles one query head and 16 positions. It multiplies them with 64 cached INT8 keys, applies the softmax in FP32 and multiplies the weights with 64 cached values. Chunks are aligned to position 0. A position therefore gets the same bits wherever a page starts, and a cache hit cannot change a reply.

Pages of up to 64 tokens are queued two at a time. Waiting for each page would let the GPU clock drop. Cancellation drains the queue before the session is reused. Streamed layers and paged experts share staging buffers, so their pages still run one by one.

The element layout inside a cooperative tensor belongs to the driver. At each start, Silex multiplies small random matrices, compares the results with FP64 and compares attention with the FP32 kernel. A failed check, an older GPU or an older system selects the kernels of the next section. Those kernels use 8 by 8 SIMD matrices, need an Apple7 GPU (M1 or newer) and pass the same FP64 check at each start. If they fail too, Silex uses plain FP32 tiles of four positions. `GET /health` reports `prompt_kernel` as `neural`, `simd` or `basic`. Prefix keys include it, so pages from one path never seed the other. `--backend metal-strict` never uses `neural`.

[Measurements and precision](../benchmarks/v0.5/README.md)

### Prompt processing and verification

Dense all-Q4 models can process two consecutive 32-token pages together. The 64-position kernel reuses each decoded weight tile across eight sets of eight rows. On this path the final prompt chunk stays at 1–32 tokens. Smaller pages, mixed models and verification retain their own kernels. Complete pages skip the vocabulary projection and end immediately after the final layer has stored its keys and values. The last layer’s attention output and feed-forward values are unused on these pages. For a 32-token Q4 page, each SIMD group handles 32 positions and eight output rows. A 64-float scratchpad per group identifies how Metal assigns 8 × 8 matrix elements to lanes. The kernel then decodes tiles into registers and accumulates four 8 × 8 products in FP32. The four groups use 1 KiB of threadgroup memory in total. Q8 keeps the staged 32 × 64 weight tile.

For the last chunk, a Q4 kernel shares each pair of output rows across four positions. A specialized Q4 vocabulary projection reads only the last position and shares activation loads over multiple output rows. The prompt path keeps the per-word reduction even when a cache hit leaves just one token. Speculative verification instead uses the same reduction as generation, with two positions per tile on the aligned Q4 path. Incomplete row groups use guarded projections.

The Metal tests compare projections with unpacked weights and check every logit and KV byte across batched and individual steps on small fixtures. A [separate checkpoint test](../benchmarks/v0.4/README.md#quality-checks) measures next-token loss on identical histories.

### Other devices

Vulkan and CUDA keep dense weights on the device but transfer activations for every projection. They share the CPU attention and normalization code. They are experimental correctness paths with significant transfer overhead. The default executable omits both optional dependencies.

## Sampling and stop sequences

A request without a temperature is greedy and follows the paths above. With a temperature, the GPU evaluates one token at a time and the CPU picks from the full FP32 logits. `top_p` keeps the smallest set of likely tokens that reaches the requested probability. The same seed, prompt, build and device repeat a reply. Sampling turns speculation off for that request.

Stop sequences are matched on text, across token boundaries. Silex holds back the characters that could still start a stop sequence, so a client never receives part of one.

## Prefix reuse

The active KV buffer is contiguous and capped at 2 GiB. Each token occupies `2 × layers × KV heads × (head dimension + 4)` bytes. Every K and V head has its own FP32 scale and signed INT8 data. Reusable pages are separate copies in an in-memory LRU and a bounded directory on disk.

With RAM reuse enabled, the active session can answer an immediate identical prompt from the KV still in place and the first greedy ID saved after the last successful request. An intervening request invalidates this shortcut before it modifies KV. `first_token_reused` distinguishes a repeat from fresh computation. Remaining tokens are generated normally. Neither the CLI benchmark without `--reuse` nor a request with `--ram-mib 0` uses this shortcut.

After a restart, for a 46-token prompt the reusable split is **32 + 13 + 1**. Silex saves the 32-token page, then saves 13 more KV entries under the hash of the first 45 tokens. The final token runs again after restoration to obtain the logits. Full pages from the generated answer are saved independently, so a later conversation turn can reuse them. A different suffix falls back to the last matching page. No completion text is memoized.

Keys incorporate a format revision, checkpoint contents, configuration, precision policy, backend and all preceding token IDs. Disk pages are written through temporary files and checked by length and BLAKE3 digest. A missing or corrupt page ends the reusable prefix. The disk budget is enforced by trimming older files after writes. The OS may keep file reads in its own RAM cache.

| Option | Default | Scope |
|---|---:|---|
| `--memory-mib` | automatic | Estimated working-set target, including active KV and the RAM cache |
| `--context` | 4096 | Active tokens including requested output, capped by model capacity |
| `--ram-mib` | 64 | Additional reusable prefix pages in RAM |
| `--disk-mib` | 256 | Directory for persistent prefix pages |
| `--speculate` | 4 | Maximum proposed IDs per pass, 0 to disable and 31 maximum |

`SILEX_HOME` overrides the cache root. The default on macOS is `~/Library/Caches/silex`. On Linux it is usually `~/.cache/silex`. The `models` folder holds checkpoints, and `prefix-v1` contains unencrypted KV data. Silex makes that folder readable by your account only. Treat it as sensitive. Disabling disk reuse leaves existing files in place. To clear old pages, stop the server and remove only the `prefix-v1` folder.

## Speculation and routing

The macOS launcher selects classic decoding. In the CLI, the default proposer finds the longest repeated suffix of two to eight tokens and suggests its continuation. `--draft <folder>` replaces lookup with a second session and requires an identical tokenizer file and matching vocabulary size. Draft generation is sequential. To test the protocol with a shared tokenizer, try `silex run "Tell a story" --model smol --draft smol`. This checks the draft protocol and usually increases latency.

The target evaluates the outstanding token and proposed continuation with a causal mask. Matching greedy IDs and the target correction are committed. After rejection, tentative slots beyond the accepted prefix are overwritten before reuse. The proposal window shrinks after a complete miss and grows after a full match. Only committed KV can reach persistent storage. The CPU path processes a verification batch sequentially. A low acceptance rate can cost more time than it saves.

### Qwen3 mixture of experts

The loader accepts both individual expert projections and the MLX `mlp.switch_mlp` layout, where the first tensor axis identifies the expert. Affine Q8 routers are unpacked into FP32. Routing, top-k probabilities, fused gate/up projections, down projections and the ordered weighted sum run on Metal. A tie favors the lower expert ID. The current Metal path supports Q4 expert matrices, up to 256 experts per layer and up to 16 selected per token. It uses the per-word FP32 reduction in both memory modes.

A fully resident bank needs no host synchronization between layers. With limited slots the host waits for routing, pins every hit, and replaces the least recently used unpinned experts. The engine submits read-ahead hints for missing matrices and loads the experts concurrently into disjoint slots. It limits each batch to the number of positions whose selections can always fit, including a worst case with no overlap. The `expert_cache` counters in the engine summary count selections and uploads since loading, including benchmark warmup. The target still evaluates every selected expert in ranking order. Paged execution drains a pass before reusing shared storage.

The CPU route uses concurrent experts and a per-layer cache of up to twice k packed experts. A prediction of the next layer’s top expert triggers a speculative load. Vulkan and CUDA project dense matrices only.

## Boundaries

The tested layouts use SiLU, full causal attention, unscaled split-half RoPE, head dimensions 64, 128 or 256, and projection widths divisible by 64. General Llama chat templates, mixed dense/sparse stacks, other fused expert formats, sliding windows, RoPE scaling and hybrid recurrent architectures are outside the current loader. Use `run --raw` for preformatted input. The chat requires ChatML markers. Only load checkpoints whose provenance you trust and keep files immutable while the process runs.

Long-context evaluation, activation-based calibration and execution on NVIDIA hardware remain open work.
