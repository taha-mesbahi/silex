# Local text API

Start `silex serve --model qwen3 --speculate 0` after pulling the preset. The server binds to `127.0.0.1:8787`. Change the port with `--port`. The model name can be `silex` or the ID returned by `/v1/models`.

On Apple Silicon, the default Metal path enables accelerated Q4 decoding on compatible wide models. Start with `--backend metal-strict` to retain the v0.2 FP32 reduction order. The server reports the active mode in `GET /health`, with `prompt_kernel` set to `neural` on M5 GPUs, `simd` on earlier Apple Silicon and `basic` when the GPU fails the startup check. Each mode has its own prefix cache keys.

`GET /health` includes the active `memory` plan with byte estimates, context capacity, streamed layer count and expert slots per layer. The HTTP summary is a startup snapshot. The CLI includes cumulative selections and uploads in `expert_cache` after each measured run with a smaller expert bank. The optional draft has its own `draft_memory` plan. A repeat of the last successful prompt can reuse its first token. Check `first_token_reused` in the metrics before comparing latency.

| Route | Result |
|---|---|
| `GET /` | Bilingual chat with live metrics |
| `GET /health` | Loaded model, active backend, context limit and matrix counts including experts |
| `GET /v1/models` | Single loaded model |
| `POST /v1/chat/completions` | OpenAI-style text response or SSE chunks |
| `POST /v1/messages` | Anthropic-style text response or named SSE events |

## OpenAI-style chat

```sh
curl -N http://127.0.0.1:8787/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "silex",
    "messages": [{"role":"user","content":"Write a haiku about the sea."}],
    "max_tokens": 64,
    "temperature": 0,
    "stream": true,
    "stream_options": {"include_usage":true},
    "silex_metrics": true
  }'
```

Read `choices[0].delta.content` as text arrives. The stream ends with a finish reason, an optional usage chunk with empty choices and `[DONE]`. Set `stream` to false for a JSON response with `choices[0].message.content`.

The optional Silex extension adds the `silex` object to streamed text and final chunks. Its fields include `ttft_ms`, `first_token_reused`, `decode_tps`, `total_ms`, `cache.ram`, `cache.disk`, `proposed`, `accepted` and `decode_passes`. Cache counts are tokens. The throughput graph plots the running average since the first token. The final chunk carries the final reason and elapsed time. On Metal, classic generation counts submitted decode passes. One additional pass can already be in the queue when an end token arrives. Its output is discarded before the next request.

## Anthropic-style messages

```sh
curl -N http://127.0.0.1:8787/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{
    "model":"silex",
    "system":"Answer in French.",
    "messages":[{"role":"user","content":"What is a compiler?"}],
    "max_tokens":96,
    "stream":true
  }'
```

The event sequence is `message_start`, `content_block_start`, one or more `content_block_delta` events when text is present, `content_block_stop`, `message_delta` and `message_stop`. Synchronous responses carry text in `content[0].text`.

## Options

| Option | Values | Default |
|---|---|---|
| `max_tokens`, `max_completion_tokens` | 1 up to the free context | 256 |
| `temperature` | 0 to 2. 0 picks the most likely token. | 0 |
| `top_p` | above 0, up to 1 | 1 |
| `seed` | integer. Repeats a sampled reply. | random |
| `stop` (OpenAI), `stop_sequences` (Anthropic) | one string or up to 8 strings | none |
| `chat_template_kwargs.enable_thinking` | `true` or `false`, for hybrid Qwen3 models | `false`, or `true` with `silex serve --think` |
| `silex_metrics` | adds live metrics to OpenAI chunks | `false` |

**The default is greedy**, unlike most hosted APIs. Set `temperature` for varied replies. With thinking enabled, the reasoning appears in the text between `<think>` and `</think>`. Silex removes it from earlier assistant messages, as the official template does.

## Client constraints

- Supply at least one message. Content is a string or a list of `text` parts. Roles are `system`, `developer`, `user` and `assistant`. A top-level `system` value is also accepted.
- The template is ChatML. Silex rejects embedded ChatML delimiters, images, tools, `n` above 1 and JSON response formats. An empty `tools` list is fine. Other unknown fields are ignored.
- The default maximum is 256 output tokens. `max_completion_tokens` takes precedence over `max_tokens`. The encoded prompt plus requested output must fit the active context. Request bodies are limited to 256 KiB.
- One active request owns the model. A busy server replies with HTTP 429. Invalid options return 400, malformed fields 422 and an unknown model 404. Errors are JSON with a `message`. A stream can emit an error if execution fails after headers are sent.
- The server does not authenticate clients. It accepts loopback hostnames and same-origin browser requests. Other processes on the same machine can use it. Keep it off shared networks. No third-party SDK compatibility or agent tool loop is guaranteed.
