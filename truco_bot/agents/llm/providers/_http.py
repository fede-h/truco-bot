import time
from typing import Any

import httpx

from truco_bot.agents.llm.port import (
    FatalProviderError,
    LLMProviderError,
    TransientProviderError,
)


def build_client(
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
) -> tuple[httpx.Client, bool]:
    """Return an httpx.Client and whether the caller owns its lifecycle."""
    if client is not None:
        return client, False
    return httpx.Client(transport=transport), True


def post_json(
    client: httpx.Client,
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
) -> tuple[dict[str, Any], float]:
    """POST JSON payload and return ``(parsed_body, latency_ms)`` with provider error mapping."""
    start = time.perf_counter()
    try:
        response = client.post(url, headers=headers, json=payload, timeout=timeout_s)
    except (httpx.TimeoutException, httpx.TransportError) as exc:
        raise TransientProviderError(f"HTTP request failed for {url}: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000.0

    status = response.status_code
    if status == 429 or 500 <= status < 600:
        snippet = response.text[:300]
        raise TransientProviderError(f"Provider returned HTTP {status}: {snippet}")
    if 400 <= status < 500:
        snippet = response.text[:300]
        raise FatalProviderError(f"Provider returned HTTP {status}: {snippet}")
    if not (200 <= status < 300):
        snippet = response.text[:300]
        raise LLMProviderError(f"Provider returned unexpected HTTP {status}: {snippet}")

    try:
        data = response.json()
    except ValueError as exc:
        raise LLMProviderError(f"Provider returned invalid JSON: {exc}") from exc

    if not isinstance(data, dict):
        raise LLMProviderError("Provider returned non-object JSON payload")

    return data, latency_ms


def optional_int(value: Any) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def optional_str(value: Any) -> str | None:
    if isinstance(value, str):
        return value
    return None
