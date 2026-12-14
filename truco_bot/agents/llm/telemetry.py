from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class LLMTelemetrySnapshot:
    calls: int
    input_tokens: int
    output_tokens: int
    total_latency_ms: float
    mean_latency_ms: float
    retry_count: int
    fallback_count: int
    fallback_rate: float
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    parse_error_count: int = 0
    provider_error_count: int = 0
    truncation_count: int = 0

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class TelemetryTracker:
    def __init__(self) -> None:
        self.reset()

    def record_call(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        latency_ms: float,
        cached_tokens: int | None = None,
        reasoning_tokens: int | None = None,
    ) -> None:
        self._calls += 1
        if input_tokens is not None:
            self._input_tokens += input_tokens
        if output_tokens is not None:
            self._output_tokens += output_tokens
        if cached_tokens is not None:
            self._cached_tokens += cached_tokens
        if reasoning_tokens is not None:
            self._reasoning_tokens += reasoning_tokens
        self._total_latency_ms += latency_ms

    def record_retry(self) -> None:
        self._retry_count += 1

    def record_fallback(self) -> None:
        self._fallback_count += 1

    def record_parse_error(self) -> None:
        self._parse_error_count += 1

    def record_provider_error(self, truncated: bool = False) -> None:
        self._provider_error_count += 1
        if truncated:
            self._truncation_count += 1

    def record_truncation(self) -> None:
        self._truncation_count += 1

    def record_decision(self, *, used_fallback: bool = False) -> None:
        self._decisions += 1
        if used_fallback:
            self._fallback_count += 1

    def snapshot(self) -> LLMTelemetrySnapshot:
        mean_latency_ms = self._total_latency_ms / self._calls if self._calls > 0 else 0.0
        denom = (
            max(self._decisions, self._fallback_count)
            if self._decisions > 0
            else max(self._calls, self._fallback_count)
        )
        fallback_rate = self._fallback_count / denom if denom > 0 else 0.0
        return LLMTelemetrySnapshot(
            calls=self._calls,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_latency_ms=self._total_latency_ms,
            mean_latency_ms=mean_latency_ms,
            retry_count=self._retry_count,
            fallback_count=self._fallback_count,
            fallback_rate=fallback_rate,
            cached_tokens=self._cached_tokens,
            reasoning_tokens=self._reasoning_tokens,
            parse_error_count=self._parse_error_count,
            provider_error_count=self._provider_error_count,
            truncation_count=self._truncation_count,
        )

    def reset(self) -> None:
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._cached_tokens = 0
        self._reasoning_tokens = 0
        self._total_latency_ms = 0.0
        self._retry_count = 0
        self._fallback_count = 0
        self._parse_error_count = 0
        self._provider_error_count = 0
        self._truncation_count = 0
        self._decisions = 0
