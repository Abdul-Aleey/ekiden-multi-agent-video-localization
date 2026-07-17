"""Thin wrapper around the Kimi K2 (ai& platform) OpenAI-compatible chat endpoint.

Business logic (prompts, what to send) lives in backend/agents/*.py and
backend/prompts.py -- this file only knows how to make the HTTP call, strip
```json fences, and parse the result.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

import httpx

from backend.config import settings
from backend.json_utils import strip_json_fence

# Real, not hypothetical: a live test hit `httpx.RemoteProtocolError: Server
# disconnected without sending a response` mid-run, and separately a 502
# wrapping an upstream 503 was reported once before -- both transient
# backend/network blips on Kimi's side, confirmed (via a retry-loop test at
# the time) to be intermittent, not a sustained outage. Bounded retry with
# backoff for exactly these transient classes; 401/400/other 4xx are NOT
# retried since retrying won't fix a bad key or a malformed request.
_RETRYABLE_STATUS_CODES = (429, 502, 503, 504)
_MAX_ATTEMPTS = 3
_RETRY_BACKOFF_BASE_S = 2.0


class KimiAPIError(Exception):
    """Raised for any Kimi API failure, with a plain-language message."""


def build_video_content(video_path: Path, prompt_text: str) -> list[dict]:
    """Content block per TECHNICAL_FLOW.md §5 -- flagged experimental, verify at check-in."""
    data = base64.b64encode(video_path.read_bytes()).decode("ascii")
    mime = "video/mp4"
    return [
        {"type": "text", "text": prompt_text},
        {"type": "video_url", "video_url": {"url": f"data:{mime};base64,{data}"}},
    ]


def call_kimi(system_prompt: str, user_content: str | list[dict], *, timeout: float = 90.0) -> dict:
    settings.require_kimi()

    url = f"{settings.kimi_api_base}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.kimi_api_key}",
    }
    body = {
        "model": settings.kimi_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }

    resp: httpx.Response | None = None
    for attempt in range(_MAX_ATTEMPTS):
        try:
            resp = httpx.post(url, headers=headers, json=body, timeout=timeout)
        except httpx.RequestError as exc:
            if attempt < _MAX_ATTEMPTS - 1:
                time.sleep(_RETRY_BACKOFF_BASE_S * (attempt + 1))
                continue
            raise KimiAPIError(
                f"Could not reach Kimi API at {url} after {_MAX_ATTEMPTS} attempts: {exc}"
            ) from exc

        if resp.status_code in _RETRYABLE_STATUS_CODES and attempt < _MAX_ATTEMPTS - 1:
            time.sleep(_RETRY_BACKOFF_BASE_S * (attempt + 1))
            continue
        break

    if resp.status_code == 401:
        raise KimiAPIError("Kimi API rejected the key (401) -- check KIMI_API_KEY in .env")
    if resp.status_code == 429:
        raise KimiAPIError(f"Kimi API rate limit hit (429) even after {_MAX_ATTEMPTS} attempts -- wait and retry")
    if resp.status_code >= 400:
        raise KimiAPIError(
            f"Kimi API error {resp.status_code} (after {_MAX_ATTEMPTS} attempt(s)): {resp.text[:500]}"
        )

    try:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError) as exc:
        raise KimiAPIError(f"Unexpected Kimi response shape: {resp.text[:500]}") from exc

    cleaned = strip_json_fence(content)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise KimiAPIError(f"Kimi response was not valid JSON: {cleaned[:500]}") from exc


def check_connection() -> tuple[bool, str]:
    """Minimal real call to verify KIMI_API_BASE/KIMI_API_KEY actually work.

    Deliberately doesn't use settings.require_kimi() -- that no-ops in demo
    mode, but this check is meant to test real connectivity regardless of
    DEMO_MODE.
    """
    if not settings.kimi_api_base or not settings.kimi_api_key:
        return False, "KIMI_API_BASE / KIMI_API_KEY not set in .env"

    url = f"{settings.kimi_api_base}/chat/completions"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {settings.kimi_api_key}",
    }
    body = {"model": settings.kimi_model, "messages": [{"role": "user", "content": "ping"}], "max_tokens": 5}

    try:
        resp = httpx.post(url, headers=headers, json=body, timeout=15.0)
    except httpx.RequestError as exc:
        return False, f"Could not reach {url}: {exc}"

    if resp.status_code == 401:
        return False, "401 Unauthorized -- check KIMI_API_KEY"
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code}: {resp.text[:200]}"
    return True, f"Connected (model={settings.kimi_model})"
