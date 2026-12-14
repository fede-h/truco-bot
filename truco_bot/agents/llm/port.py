from dataclasses import dataclass
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    model: str
    messages: tuple[LLMMessage, ...]
    temperature: float | None
    max_tokens: int
    timeout_s: float
    json_mode: bool = True
    reasoning_effort: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    content: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    raw_model: str | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None
    reasoning_content: str | None = None
    finish_reason: str | None = None
    served_model: str | None = None


class LLMProvider(Protocol):
    def complete(self, request: LLMRequest) -> LLMResponse: ...


class LLMProviderError(Exception):
    """Base error for LLM provider failures."""

    def __init__(self, message: str, *, partial_response: LLMResponse | None = None) -> None:
        self.partial_response = partial_response
        super().__init__(message)


class TransientProviderError(LLMProviderError):
    """Retryable provider error (429, 5xx, network or read timeouts)."""

    def __init__(
        self,
        message: str,
        *,
        retry_after_s: float | None = None,
        partial_response: LLMResponse | None = None,
    ) -> None:
        self.retry_after_s = retry_after_s
        super().__init__(message, partial_response=partial_response)


class FatalProviderError(LLMProviderError):
    """Non-retryable provider error (400, 401, 403, 404, invalid config)."""


class BudgetExceededError(LLMProviderError):
    """Raised when an agent exceeds its configured max_calls budget."""


class ReasoningTruncationError(LLMProviderError):
    """Raised when a provider truncates output with empty content due to token budget."""
