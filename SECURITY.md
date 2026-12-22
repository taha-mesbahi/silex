# Security

## Report a vulnerability

Use **Security → Report a vulnerability** on the GitHub repository. The report stays private until a fix is available. Please include the version, the platform and the smallest input that shows the problem. Do not open a public issue for a vulnerability.

Only the latest release receives fixes.

## What Silex protects

| Area | Behavior |
|---|---|
| Network | The server binds to `127.0.0.1` only. It rejects other `Host` names and cross-origin requests, which blocks DNS rebinding and other websites. |
| Browser | A strict Content Security Policy allows no inline script and no remote resource. Generated text is inserted as text nodes, never as HTML. |
| Downloads | `silex pull` uses HTTPS only, including after a redirect. Each file is pinned to a repository revision and a SHA-256 digest. The final name appears after the check. |
| Prompts | No telemetry and no account. Prompt text is never written to disk. |
| Prefix cache | Reusable attention state is derived from your prompts. The folder is readable by your account only. It is not encrypted. Use `--disk-mib 0` to disable it. |
| Checkpoints | Tensor shapes, offsets and sizes are validated before use. SafeTensors holds data, not code. |
| Releases | The archive lists the SHA-256 digest of the executable. It is not signed with an Apple Developer ID. |

## What Silex does not protect

- The API has no authentication. Any program running on the same machine can use it. Do not forward the port to a network.
- One request runs at a time and a long request blocks the next one. There is no rate limit.
- A model can produce wrong or harmful text. Silex applies no content filter.
- Load only checkpoints whose origin you trust, and keep their files unchanged while Silex runs.

## Known advisory

`cargo audit` reports RUSTSEC-2024-0436 because the `paste` crate is no longer maintained. It is a build-time macro pulled in by `metal` and `tokenizers`. The advisory describes no vulnerability and has no fixed version.
