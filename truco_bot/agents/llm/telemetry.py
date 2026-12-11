from dataclasses import dataclass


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

    def to_dict(self) -> dict[str, int | float]:
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_latency_ms": self.total_latency_ms,
            "mean_latency_ms": self.mean_latency_ms,
            "retry_count": self.retry_count,
            "fallback_count": self.fallback_count,
            "fallback_rate": self.fallback_rate,
        }


class TelemetryTracker:
    def __init__(self) -> None:
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_latency_ms = 0.0
        self._retry_count = 0
        self._fallback_count = 0
        self._decisions = 0

    def record_call(
        self,
        input_tokens: int | None,
        output_tokens: int | None,
        latency_ms: float,
    ) -> None:
        self._calls += 1
        if input_tokens is not None:
            self._input_tokens += input_tokens
        if output_tokens is not None:
            self._output_tokens += output_tokens
        self._total_latency_ms += latency_ms

    def record_retry(self) -> None:
        self._retry_count += 1

    def record_fallback(self) -> None:
        self._fallback_count += 1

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
        )

    def reset(self) -> None:
        self._calls = 0
        self._input_tokens = 0
        self._output_tokens = 0
        self._total_latency_ms = 0.0
        self._retry_count = 0
        self._fallback_count = 0
        self._decisions = 0
