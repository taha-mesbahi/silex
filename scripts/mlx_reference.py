"""Optional MLX-LM runtime comparison using locally installed weights."""

from time import perf_counter


def measure(folder, prompt, prompt_count, samples, cap, report, expected_ids=None):
    import mlx.core as mx
    import mlx_lm

    model, tokenizer = mlx_lm.load(str(folder))
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    report["mlx_lm"] = mlx_lm.__version__
    report["mlx"] = mx.__version__
    assert len(ids) == prompt_count
    if expected_ids is not None and ids != expected_ids:
        raise RuntimeError("MLX-LM tokenized the prompt differently")
    runs = []
    for i in range(samples + 1):
        output = []
        first = None
        mx.synchronize()
        start = perf_counter()
        for response in mlx_lm.stream_generate(
            model, tokenizer, prompt=ids, max_tokens=cap
        ):
            if response.token in tokenizer.eos_token_ids:
                break
            now = perf_counter()
            if first is None:
                first = now
            output.append(int(response.token))
        elapsed = perf_counter() - start
        if not output:
            raise RuntimeError("empty MLX response")
        runs.append(
            {
                "ids": output,
                "metrics": {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(output),
                    "ttft_ms": 1000 * (first - start),
                    "decode_tps": (len(output) - 1) / max(1e-9, now - first),
                    "total_ms": 1000 * elapsed,
                },
            }
        )
    return runs[1:]
