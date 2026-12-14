"""End-to-end and unit tests for LLM agent integration in the evaluation harness."""

import json
from pathlib import Path

import pytest

from truco_bot.agents.baselines.heuristic import HeuristicAgent
from truco_bot.agents.baselines.random import RandomAgent
from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import LLMAgentConfig
from truco_bot.agents.llm.port import BudgetExceededError, LLMRequest, LLMResponse
from truco_bot.eval.benchmark import load_agent
from truco_bot.eval.config import ShowdownConfig
from truco_bot.eval.runner import format_showdown_summary
from truco_bot.eval.showdown import ShowdownRunner, _merge_telemetry


class TestShowdownConfigMaxCalls:
    def test_max_calls_defaults_to_none(self) -> None:
        cfg = ShowdownConfig(candidate="random", opponents=["heuristic"])
        assert cfg.max_calls is None
        assert cfg.to_dict()["max_calls"] is None

    def test_max_calls_from_dict_and_yaml(self, tmp_path: Path) -> None:
        cfg_dict = ShowdownConfig.from_dict(
            {
                "candidate": "gpt-4o-mini",
                "opponents": ["heuristic"],
                "n_matches": 5,
                "seed": 7,
                "max_calls": 25,
            }
        )
        assert cfg_dict.max_calls == 25
        assert cfg_dict.to_dict()["max_calls"] == 25

        yaml_file = tmp_path / "showdown.yaml"
        yaml_file.write_text(
            "candidate: gpt-4o-mini\nopponents:\n  - random\nn_matches: 3\nmax_calls: 15\n",
            encoding="utf-8",
        )
        cfg_yaml = ShowdownConfig.from_yaml(yaml_file)
        assert cfg_yaml.max_calls == 15

    @pytest.mark.parametrize("bad_max_calls", [0, -1, -100, True, False, "10", 1.5])
    def test_max_calls_rejects_invalid_values(self, bad_max_calls: object) -> None:
        with pytest.raises(ValueError, match="max_calls"):
            ShowdownConfig.from_dict(
                {
                    "candidate": "gpt-4o-mini",
                    "opponents": ["random"],
                    "max_calls": bad_max_calls,
                }
            )


class TestLoadAgentLLMResolution:
    def test_resolves_local_yaml_preset_without_api_key(self) -> None:
        agent = load_agent("ollama-qwen", seed=123, max_calls=15)
        assert isinstance(agent, LLMAgent)
        assert agent.config.name == "ollama-qwen"
        assert agent.config.provider == "openai_compat"
        assert agent.config.model == "qwen2.5:14b"
        assert agent.config.max_calls == 15

    def test_resolves_cloud_yaml_preset_with_env_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
        agent = load_agent("gpt-4o-mini", max_calls=10)
        assert isinstance(agent, LLMAgent)
        assert agent.config.name == "gpt-4o-mini"
        assert agent.config.provider == "openai"
        assert agent.config.model == "gpt-4o-mini"
        assert agent.config.max_calls == 10

    def test_resolves_ad_hoc_llm_spec(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
        agent = load_agent("llm:anthropic/claude-sonnet-4-20250514", seed=9, max_calls=20)
        assert isinstance(agent, LLMAgent)
        assert agent.config.name == "llm:anthropic/claude-sonnet-4-20250514"
        assert agent.config.provider == "anthropic"
        assert agent.config.model == "claude-sonnet-4-20250514"
        assert agent.config.max_calls == 20

    def test_preserves_baselines_and_rejects_unknown_agents(self) -> None:
        assert isinstance(load_agent("random", seed=1), RandomAgent)
        assert isinstance(load_agent("heuristic"), HeuristicAgent)
        with pytest.raises(ValueError, match="Unknown agent"):
            load_agent("definitely-not-an-agent")


class _DeterministicFakeProvider:
    """Zero-HTTP fake LLMProvider that picks the first legal action from the prompt."""

    def __init__(
        self,
        *,
        input_tokens: int = 100,
        output_tokens: int = 20,
        cached_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        latency_ms: float = 12.5,
        malformed_call_indices: set[int] | None = None,
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cached_tokens = cached_tokens
        self.reasoning_tokens = reasoning_tokens
        self.latency_ms = latency_ms
        self.malformed_call_indices = malformed_call_indices or set()
        self.call_count = 0

    def _extract_first_legal_action(self, request: LLMRequest) -> str:
        # Read the initial user prompt containing the legal actions list.
        user_msg = next(m.content for m in request.messages if m.role == "user")
        in_legal = False
        for line in user_msg.splitlines():
            if line.startswith("Legal actions"):
                in_legal = True
                continue
            if in_legal and line.startswith("- "):
                return line[2:].split()[0]
        raise AssertionError("No legal actions found in prompt")

    def complete(self, request: LLMRequest) -> LLMResponse:
        idx = self.call_count
        self.call_count += 1
        if idx in self.malformed_call_indices:
            content = "not valid json"
        else:
            action_name = self._extract_first_legal_action(request)
            content = json.dumps({"action": action_name, "reasoning": f"picked {action_name}"})
        return LLMResponse(
            content=content,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            latency_ms=self.latency_ms,
            raw_model=request.model,
            cached_tokens=self.cached_tokens,
            reasoning_tokens=self.reasoning_tokens,
        )


class _SpyLLMAgent(LLMAgent):
    """LLMAgent subclass that counts reset() invocations to verify per-hand lifecycle."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1
        super().reset()


def _make_mock_llm_agent(
    name: str = "mock-llm",
    *,
    provider: _DeterministicFakeProvider | None = None,
    max_retries: int = 1,
    max_calls: int | None = None,
    spy: bool = False,
) -> LLMAgent:
    cfg = LLMAgentConfig(
        name=name,
        provider="openai",
        model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        max_retries=max_retries,
        max_calls=max_calls,
    )
    prov = provider if provider is not None else _DeterministicFakeProvider()
    cls = _SpyLLMAgent if spy else LLMAgent
    return cls(config=cfg, provider=prov, seed=42, sleep_fn=lambda _: None)


class TestShowdownLLMIntegration:
    def test_duplicate_hand_scoring_reset_and_telemetry(self) -> None:
        # Inject one malformed output on call 0 (recovered by retry on call 1),
        # and two consecutive malformed outputs on calls 2 & 3 (triggers 1 fallback with max_retries=1).
        provider = _DeterministicFakeProvider(
            input_tokens=80,
            output_tokens=15,
            cached_tokens=30,
            reasoning_tokens=10,
            latency_ms=10.0,
            malformed_call_indices={0, 2, 3},
        )
        spy_agent = _make_mock_llm_agent(
            "mock-llm",
            provider=provider,
            max_retries=1,
            spy=True,
        )
        assert isinstance(spy_agent, _SpyLLMAgent)

        def loader(name: str, *_args, **_kwargs):
            if name == "mock-llm":
                return spy_agent
            return load_agent(name)

        cfg = ShowdownConfig(candidate="mock-llm", opponents=["heuristic"], n_matches=3, seed=42)
        results = ShowdownRunner(agent_loader=loader).run_showdown(cfg)
        res = results["heuristic"]

        # Duplicate-hand scoring invariants
        assert res["wins"] + res["losses"] + res["draws"] == 3
        assert isinstance(res["net_points"], int)
        assert res["avg_delta"] == pytest.approx(res["net_points"] / 3)
        assert 0.0 <= res["win_rate"] <= 100.0

        # reset() called before every single hand (2 hands per duplicate match)
        assert spy_agent.reset_calls == 6

        # Telemetry aggregated into MatchupResult
        assert "llm_telemetry" in res
        snap = res["llm_telemetry"]["mock-llm"]
        assert snap["calls"] == provider.call_count
        assert snap["calls"] >= 4
        assert snap["input_tokens"] == provider.call_count * 80
        assert snap["output_tokens"] == provider.call_count * 15
        assert snap["cached_tokens"] == provider.call_count * 30
        assert snap["reasoning_tokens"] == provider.call_count * 10
        assert snap["mean_latency_ms"] == pytest.approx(10.0)
        assert snap["retry_count"] == 2  # call 0 retry + call 2 retry
        assert snap["parse_error_count"] == 3  # calls 0, 2, 3 malformed
        assert snap["provider_error_count"] == 0
        assert snap["truncation_count"] == 0
        assert snap["fallback_count"] == 1  # calls 2 & 3 exhausted -> 1 fallback
        assert 0.0 < snap["fallback_rate"] <= 1.0

    def test_llm_vs_llm_symmetry_and_both_telemetry_recorded(self) -> None:
        def loader(name: str, *_args, **_kwargs):
            if name in ("llm-a", "llm-b"):
                return _make_mock_llm_agent(name, max_retries=0)
            return load_agent(name)

        cfg = ShowdownConfig(candidate="llm-a", opponents=["llm-b"], n_matches=4, seed=99)
        res = ShowdownRunner(agent_loader=loader).run_showdown(cfg)["llm-b"]

        # Identical deterministic agents in duplicate matches must tie 0-0
        assert res["net_points"] == 0
        assert res["wins"] == res["losses"]
        assert res["avg_delta"] == 0.0
        assert set(res["llm_telemetry"].keys()) == {"llm-a", "llm-b"}
        assert res["llm_telemetry"]["llm-a"]["calls"] > 0
        assert res["llm_telemetry"]["llm-b"]["calls"] > 0

    def test_non_llm_matchup_has_no_llm_telemetry(self) -> None:
        cfg = ShowdownConfig(candidate="heuristic", opponents=["random"], n_matches=2, seed=7)
        res = ShowdownRunner().run_showdown(cfg)["random"]
        assert "llm_telemetry" not in res


class TestShowdownMaxCallsGuardrail:
    def test_max_calls_propagated_and_raises_budget_exceeded(self) -> None:
        provider = _DeterministicFakeProvider()
        llm_agent = _make_mock_llm_agent("mock-llm", provider=provider, max_calls=None)

        def loader(name: str):
            if name == "mock-llm":
                return llm_agent
            return load_agent(name)

        cfg = ShowdownConfig(
            candidate="mock-llm",
            opponents=["heuristic"],
            n_matches=5,
            seed=42,
            max_calls=3,
        )
        with pytest.raises(BudgetExceededError):
            ShowdownRunner(agent_loader=loader).run_showdown(cfg)

        assert provider.call_count == 3
        assert llm_agent.telemetry.snapshot().calls == 3

    def test_max_calls_passed_to_default_load_agent(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _DeterministicFakeProvider()
        monkeypatch.setattr(
            "truco_bot.agents.llm.registry.build_provider",
            lambda config, environ=None: provider,
        )

        cfg = ShowdownConfig(
            candidate="ollama-qwen",
            opponents=["random"],
            n_matches=5,
            seed=42,
            max_calls=2,
        )
        with pytest.raises(BudgetExceededError):
            ShowdownRunner().run_showdown(cfg)

        assert provider.call_count == 2


class TestShowdownSummaryFormatting:
    def test_summary_displays_llm_telemetry_when_present(self) -> None:
        provider = _DeterministicFakeProvider(
            input_tokens=120,
            output_tokens=30,
            latency_ms=25.0,
            malformed_call_indices={0},
        )
        llm_agent = _make_mock_llm_agent("mock-llm", provider=provider, max_retries=1)

        def loader(name: str):
            return llm_agent if name == "mock-llm" else load_agent(name)

        cfg = ShowdownConfig(candidate="mock-llm", opponents=["heuristic"], n_matches=2, seed=42)
        results = ShowdownRunner(agent_loader=loader).run_showdown(cfg)
        summary = format_showdown_summary(cfg.candidate, results)

        snap = results["heuristic"]["llm_telemetry"]["mock-llm"]
        assert "Showdown Results for mock-llm" in summary
        assert "heuristic" in summary
        assert "[LLM: mock-llm]" in summary
        assert f"calls={snap['calls']}" in summary
        assert f"{snap['input_tokens']}in/{snap['output_tokens']}out" in summary
        assert "25.0ms" in summary
        assert f"retries={snap['retry_count']}" in summary
        assert f"fallbacks={snap['fallback_count']}" in summary

    def test_summary_omits_llm_telemetry_for_non_llm_matchup(self) -> None:
        cfg = ShowdownConfig(candidate="heuristic", opponents=["random"], n_matches=2, seed=42)
        results = ShowdownRunner().run_showdown(cfg)
        summary = format_showdown_summary(cfg.candidate, results)

        assert "Showdown Results for heuristic" in summary
        assert "random" in summary
        assert "[LLM:" not in summary


class TestMergeTelemetry:
    def test_merges_full_telemetry_counters_including_new_fields(self) -> None:
        first = {
            "calls": 3,
            "input_tokens": 300,
            "output_tokens": 60,
            "total_latency_ms": 150.0,
            "mean_latency_ms": 50.0,
            "retry_count": 1,
            "fallback_count": 0,
            "fallback_rate": 0.0,
            "cached_tokens": 120,
            "reasoning_tokens": 40,
            "parse_error_count": 1,
            "provider_error_count": 0,
            "truncation_count": 0,
        }
        second = {
            "calls": 2,
            "input_tokens": 200,
            "output_tokens": 40,
            "total_latency_ms": 100.0,
            "mean_latency_ms": 50.0,
            "retry_count": 0,
            "fallback_count": 1,
            "fallback_rate": 0.5,
            "cached_tokens": 80,
            "reasoning_tokens": 25,
            "parse_error_count": 0,
            "provider_error_count": 1,
            "truncation_count": 1,
        }
        merged = _merge_telemetry(first, second)
        assert merged["calls"] == 5
        assert merged["input_tokens"] == 500
        assert merged["output_tokens"] == 100
        assert merged["cached_tokens"] == 200
        assert merged["reasoning_tokens"] == 65
        assert merged["total_latency_ms"] == pytest.approx(250.0)
        assert merged["mean_latency_ms"] == pytest.approx(50.0)
        assert merged["retry_count"] == 1
        assert merged["fallback_count"] == 1
        assert merged["fallback_rate"] == pytest.approx(0.25)
        assert merged["parse_error_count"] == 1
        assert merged["provider_error_count"] == 1
        assert merged["truncation_count"] == 1

    def test_merges_legacy_telemetry_dicts_missing_new_fields(self) -> None:
        legacy = {
            "calls": 2,
            "input_tokens": 100,
            "output_tokens": 20,
            "total_latency_ms": 80.0,
            "mean_latency_ms": 40.0,
            "retry_count": 0,
            "fallback_count": 0,
            "fallback_rate": 0.0,
        }
        merged = _merge_telemetry(legacy, legacy)
        assert merged["cached_tokens"] == 0
        assert merged["reasoning_tokens"] == 0
        assert merged["parse_error_count"] == 0
        assert merged["provider_error_count"] == 0
        assert merged["truncation_count"] == 0
