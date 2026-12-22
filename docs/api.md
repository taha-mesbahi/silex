# Local text API

Start `silex serve --model qwen3 --speculate 0` after pulling the preset. The server binds to `127.0.0.1:8787`. Change the port with `--port`. The model name can be `silex` or the ID returned by `/v1/models`.

On Apple Silicon, the default Metal path enables accelerated Q4 decoding on compatible wide models. Start with `--backend metal-strict` to retain the v0.2 FP32 reduction order. The server reports the active mode in `GET /health` and uses separate prefix cache keys for each mode.

| Route | Result |
|---|---|
| `GET /` | Bilingual chat with live metrics |
| `GET /health` | Loaded model, active backend, context limit and static matrix counts |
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

The optional Silex extension adds the `silex` object to streamed text and final chunks. Its fields include `ttft_ms`, `decode_tps`, `total_ms`, `cache.ram`, `cache.disk`, `proposed`, `accepted` and `decode_passes`. Cache counts are tokens. The throughput graph plots the running average since the first token. The final chunk carries the final reason and elapsed time. On Metal, classic generation counts submitted decode passes. One additional pass can already be in the queue when an end token arrives. Its output is discarded before the next request.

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

## Client constraints

- Supply nonempty messages with string content. Supported roles are system, user and assistant. A top-level system string is also accepted.
- The model uses a fixed ChatML template. The server rejects embedded ChatML delimiters, tools, multiple choices and nonzero temperatures. Unsupported extra fields can be ignored. Omit sampling options, stop sequences, images and tool definitions.
- The default maximum is 256 output tokens. `max_completion_tokens` takes precedence over `max_tokens`. The encoded prompt plus requested output must fit the active context. Request bodies are limited to 256 KiB.
- One active request owns the model. A busy server replies with HTTP 429. Invalid options return 400, an unknown model returns 404. A stream can emit an error if execution fails after headers are sent.
- The server does not authenticate clients. It accepts loopback hostnames and same-origin browser requests. Other processes on the same machine can use it. Keep it off shared networks. No third-party SDK compatibility or agent tool loop is guaranteed.
