#!/usr/bin/env python3
"""Exercise the installed binary and both APIs, using an already downloaded preset."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--binary", default="target/release/silex")
parser.add_argument("--model", default="qwen")
parser.add_argument("--backend", default="auto")
parser.add_argument("--speculate", type=int, default=0)
args = parser.parse_args()
binary = str(Path(args.binary).resolve())


def ask(endpoint, data=None, headers=None, status=200):
    body = None if data is None else json.dumps(data).encode()
    request = Request(
        base + endpoint,
        data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urlopen(request, timeout=90) as r:
            assert r.status == status
            if data and data.get("stream"):
                return [
                    line[5:].strip()
                    for line in r.read().decode().splitlines()
                    if line.startswith("data:")
                ]
            return json.load(r)
    except HTTPError as err:
        if err.code != status:
            raise
        return json.load(err)


with tempfile.TemporaryDirectory() as work:
    cache = Path.home() / (
        "Library/Caches" if os.uname().sysname == "Darwin" else ".cache"
    )
    path = Path(os.environ.get("SILEX_HOME", cache / "silex")) / "models" / args.model
    env = dict(os.environ, SILEX_HOME=work)
    command = [
        binary,
        "--model",
        str(path),
        "--backend",
        args.backend,
        "--speculate",
        str(args.speculate),
    ]
    prompt = "What is the capital of France? Give only the city name."
    start = time.monotonic()
    proc = subprocess.Popen(
        command + ["serve", "--port", "0"], env=env, stderr=subprocess.PIPE, text=True
    )
    try:
        for line in proc.stderr:
            if "http://127.0.0.1:" in line:
                base = line.split()[-1]
                break
            print(line, end="")
        else:
            raise RuntimeError("local server failed to start")
        model = ask("/health")
        assert model["model"] == ask("/v1/models")["data"][0]["id"]
        request = {
            "model": "silex",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 24,
        }
        assert model["speculate"] == args.speculate
        expected = ask("/v1/chat/completions", request)["choices"][0]["message"][
            "content"
        ]
        assert "Paris" in expected, expected
        full = ask("/v1/messages", request)
        assert full["content"][0]["text"] == expected
        events = ask(
            "/v1/chat/completions", {**request, "stream": True, "silex_metrics": True}
        )
        assert events[-1] == "[DONE]"
        chunks = [json.loads(e) for e in events[:-1]]
        assert (
            "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
            == expected
        )
        metrics = chunks[-1]["silex"]
        assert metrics["cache"]["ram"] == metrics["prompt_tokens"]
        assert metrics["first_token_reused"]
        if not args.speculate:
            assert metrics["proposed"] == metrics["accepted"] == 0
        messages = list(
            map(json.loads, ask("/v1/messages", {**request, "stream": True}))
        )
        assert (
            messages[0]["type"] == "message_start"
            and messages[-1]["type"] == "message_stop"
        )
        assert (
            "".join(
                m["delta"]["text"]
                for m in messages
                if m["type"] == "content_block_delta"
            )
            == expected
        )
        ask("/v1/messages", {**request, "max_tokens": 999999}, status=400)
        ask("/v1/chat/completions", {**request, "temperature": 0.8}, status=400)
        ask("/v1/chat/completions", {**request, "model": "missing"}, status=404)
        ask("/health", headers={"Origin": "https://example.org"}, status=403)
        ask("/health", headers={"Host": "example.org"}, status=403)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise
    restarted = json.loads(
        subprocess.check_output(
            command + ["run", prompt, "--json", "--max-tokens", "24"], env=env
        )
    )
    assert restarted["text"] == expected
    assert restarted["metrics"]["cache"]["disk"] == metrics["prompt_tokens"] - 1
    print(
        model["model"],
        model["backend"],
        "JSON, SSE, rejection and disk restart passed in",
        round(time.monotonic() - start, 1),
        "s",
    )
