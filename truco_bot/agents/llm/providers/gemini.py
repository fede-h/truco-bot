from typing import Any

import httpx

from truco_bot.agents.llm.port import LLMProviderError, LLMRequest, LLMResponse
from truco_bot.agents.llm.providers._http import (
    build_client,
    optional_int,
    optional_str,
    post_json,
)


class GeminiAdapter:
    """HTTP adapter for Google Gemini generateContent API."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        transport: httpx.BaseTransport | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client, self._owns_client = build_client(transport=transport, client=client)

    def complete(self, request: LLMRequest) -> LLMResponse:
        url = f"{self._base_url}/v1beta/models/{request.model}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key,
            "content-type": "application/json",
        }

        system_parts = [m.content for m in request.messages if m.role == "system"]
        contents = [
            {
                "role": "model" if m.role == "assistant" else "user",
                "parts": [{"text": m.content}],
            }
            for m in request.messages
            if m.role != "system"
        ]

        generation_config: dict[str, Any] = {
            "maxOutputTokens": request.max_tokens,
        }
        if request.temperature is not None:
            generation_config["temperature"] = request.temperature
        if request.json_mode:
            generation_config["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": generation_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        data, latency_ms = post_json(
            self._client,
            url,
            headers=headers,
            payload=payload,
            timeout_s=request.timeout_s,
        )

        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise LLMProviderError("Gemini response missing candidates")
        first = candidates[0]
        content_obj = first.get("content") if isinstance(first, dict) else None
        parts = content_obj.get("parts") if isinstance(content_obj, dict) else None
        if not isinstance(parts, list) or not parts:
            raise LLMProviderError("Gemini response missing content parts")

        text_chunks = [
            part["text"]
            for part in parts
            if isinstance(part, dict)
            and isinstance(part.get("text"), str)
            and part.get("thought") is not True
        ]
        if not text_chunks:
            raise LLMProviderError("Gemini response contained no text parts")

        usage = data.get("usageMetadata")
        usage_dict = usage if isinstance(usage, dict) else {}
        return LLMResponse(
            content="".join(text_chunks),
            input_tokens=optional_int(usage_dict.get("promptTokenCount")),
            output_tokens=optional_int(usage_dict.get("candidatesTokenCount")),
            latency_ms=latency_ms,
            raw_model=optional_str(data.get("modelVersion")),
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
