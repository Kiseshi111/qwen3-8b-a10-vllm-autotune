#!/usr/bin/env python3
"""Contract smoke test for vLLM OpenAI-compatible chat endpoint.

Checks:
1. GET /health returns HTTP 200.
2. POST /v1/chat/completions (non-streaming, thinking disabled) returns '323' for 17 * 19.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


BASE_URL = os.environ.get("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", "qwen3-8b")
TIMEOUT_S = int(os.environ.get("SMOKE_TIMEOUT_S", "60"))


def check_health() -> None:
    url = f"{BASE_URL}/health"
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as resp:
            if resp.status != 200:
                raise RuntimeError(f"/health returned HTTP {resp.status}")
    except urllib.error.URLError as exc:
        raise RuntimeError(f"/health failed: {exc}") from exc
    print(f"[OK] {url} -> 200")


def check_chat_contract() -> None:
    url = f"{BASE_URL}/v1/chat/completions"
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "只回答最终数字，不要输出推导过程。"},
            {"role": "user", "content": "17 乘以 19 等于多少？"},
        ],
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"/v1/chat/completions failed: {exc}") from exc

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"Empty choices in response: {body}")

    message = choices[0].get("message") or {}
    content = (message.get("content") or "").strip()
    if not content:
        raise RuntimeError(
            "Empty content returned (check thinking flag / max_tokens). "
            f"Raw message: {message}"
        )

    if "323" not in content:
        raise RuntimeError(f"Expected '323' in content, got: {content!r}")

    print(f"[OK] chat contract passed -> content={content!r}")


def main() -> int:
    try:
        check_health()
        check_chat_contract()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
