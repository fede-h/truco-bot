from pathlib import Path

import pytest

from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import LLMAgentConfig
from truco_bot.agents.llm.port import FatalProviderError
from truco_bot.agents.llm.providers import AnthropicAdapter, GeminiAdapter, OpenAICompatAdapter
from truco_bot.agents.llm.registry import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_CONFIG_PATH,
    build_provider,
    create_llm_agent,
    is_preset_available,
    list_available_presets,
    load_presets,
    parse_llm_spec,
    resolve_agent_config,
)


class TestLoadPresets:
    def test_loads_committed_default_yaml_presets(self) -> None:
        assert DEFAULT_CONFIG_PATH.is_file()
        presets = load_presets()

        assert set(presets.keys()) == {
            "gpt-4o-mini",
            "claude-sonnet",
            "gemini-flash",
            "ollama-qwen",
            "50x-qwen3.8-27b",
            "50x-qwen3.8-27b-bf16",
            "50x-deepseek-v4.1-flash",
            "50x-glm-5.3-flash",
            "50x-glm-5.3",
            "ocgo-beam-contributor",
            "ocgo-muse-ember-1.1-free",
            "ocgo-subq-savant-1.4-free",
            "ocgo-iceman-contributor-free",
        }
        assert presets["gpt-4o-mini"].provider == "openai"
        assert presets["gpt-4o-mini"].model == "gpt-4o-mini"
        assert presets["gpt-4o-mini"].api_key_env == "OPENAI_API_KEY"
        assert presets["gpt-4o-mini"].temperature == 0.2

        assert presets["claude-sonnet"].provider == "anthropic"
        assert presets["claude-sonnet"].model == "claude-sonnet-4-20250514"
        assert presets["claude-sonnet"].api_key_env == "ANTHROPIC_API_KEY"

        assert presets["gemini-flash"].provider == "gemini"
        assert presets["gemini-flash"].model == "gemini-2.5-flash"
        assert presets["gemini-flash"].api_key_env == "GEMINI_API_KEY"

        assert presets["ollama-qwen"].provider == "openai_compat"
        assert presets["ollama-qwen"].model == "qwen2.5:14b"
        assert presets["ollama-qwen"].base_url == "http://localhost:11434/v1"
        assert presets["ollama-qwen"].api_key_env is None

    def test_loads_custom_temp_yaml_with_optional_fields(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "custom_agents.yaml"
        cfg_file.write_text(
            """\
agents:
  openrouter-claude:
    provider: openai_compat
    model: anthropic/claude-3.5-sonnet
    api_key_env: OPENROUTER_API_KEY
    base_url: https://openrouter.ai/api/v1
    temperature: 0.1
    max_tokens: 512
    timeout_s: 45.0
    max_retries: 3
    max_calls: 100
    reasoning_effort: low
""",
            encoding="utf-8",
        )

        presets = load_presets(cfg_file)
        cfg = presets["openrouter-claude"]
        assert cfg == LLMAgentConfig(
            name="openrouter-claude",
            provider="openai_compat",
            model="anthropic/claude-3.5-sonnet",
            api_key_env="OPENROUTER_API_KEY",
            base_url="https://openrouter.ai/api/v1",
            temperature=0.1,
            max_tokens=512,
            timeout_s=45.0,
            max_retries=3,
            max_calls=100,
            reasoning_effort="low",
        )

    @pytest.mark.parametrize("bad_effort", ["", "   ", 123, True, ["low"]])
    def test_raises_on_invalid_reasoning_effort_in_yaml(
        self, tmp_path: Path, bad_effort: object
    ) -> None:
        cfg_file = tmp_path / "bad_effort.yaml"
        raw_val = (
            f'"{bad_effort}"'
            if isinstance(bad_effort, str)
            else ("true" if bad_effort is True else str(bad_effort))
        )
        cfg_file.write_text(
            f"""\
agents:
  bad-bot:
    provider: openai_compat
    model: test-model
    reasoning_effort: {raw_val}
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="reasoning_effort"):
            load_presets(cfg_file)

    def test_allows_null_or_omitted_reasoning_effort_in_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "null_effort.yaml"
        cfg_file.write_text(
            """\
agents:
  explicit-null:
    provider: openai_compat
    model: test-model
    reasoning_effort: null
  omitted:
    provider: openai_compat
    model: test-model
""",
            encoding="utf-8",
        )
        presets = load_presets(cfg_file)
        assert presets["explicit-null"].reasoning_effort is None
        assert presets["omitted"].reasoning_effort is None
        assert presets["omitted"].downgrade_reasoning_on_truncation is True

    def test_loads_downgrade_reasoning_on_truncation_from_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "downgrade.yaml"
        cfg_file.write_text(
            """\
agents:
  default-downgrade:
    provider: openai_compat
    model: test-model
  explicit-true:
    provider: openai_compat
    model: test-model
    downgrade_reasoning_on_truncation: true
  explicit-false:
    provider: openai_compat
    model: test-model
    downgrade_reasoning_on_truncation: false
""",
            encoding="utf-8",
        )
        presets = load_presets(cfg_file)
        assert presets["default-downgrade"].downgrade_reasoning_on_truncation is True
        assert presets["explicit-true"].downgrade_reasoning_on_truncation is True
        assert presets["explicit-false"].downgrade_reasoning_on_truncation is False

    @pytest.mark.parametrize("bad_value", ['"false"', "1", "0", "null", "[true]"])
    def test_raises_on_non_bool_downgrade_reasoning_on_truncation(
        self, tmp_path: Path, bad_value: str
    ) -> None:
        cfg_file = tmp_path / "bad_downgrade.yaml"
        cfg_file.write_text(
            f"""\
agents:
  bad-bot:
    provider: openai_compat
    model: test-model
    downgrade_reasoning_on_truncation: {bad_value}
""",
            encoding="utf-8",
        )
        with pytest.raises(TypeError, match="downgrade_reasoning_on_truncation"):
            load_presets(cfg_file)

    def test_raises_on_missing_explicit_config_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_presets(tmp_path / "does_not_exist.yaml")

    def test_raises_on_invalid_provider_in_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text(
            """\
agents:
  bad-bot:
    provider: unknown_vendor
    model: foo
""",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported provider"):
            load_presets(cfg_file)

    def test_allows_null_or_omitted_temperature_in_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "temperature.yaml"
        cfg_file.write_text(
            """\
agents:
  explicit-null:
    provider: openai_compat
    model: subq-savant-1.4-free
    temperature: null
  omitted:
    provider: openai_compat
    model: beam-contributor
  explicit-zero:
    provider: openai_compat
    model: beam-contributor
    temperature: 0.0
""",
            encoding="utf-8",
        )
        presets = load_presets(cfg_file)
        assert presets["explicit-null"].temperature is None
        assert presets["omitted"].temperature == 0.2
        assert presets["explicit-zero"].temperature == 0.0

    def test_loads_extra_headers_from_yaml(self, tmp_path: Path) -> None:
        cfg_file = tmp_path / "headers.yaml"
        cfg_file.write_text(
            """\
agents:
  with-headers:
    provider: openai_compat
    model: test-model
    extra_headers:
      X-Custom-Header: value-1
      User-Agent: custom-ua/1.0
  null-headers:
    provider: openai_compat
    model: test-model
    extra_headers: null
""",
            encoding="utf-8",
        )
        presets = load_presets(cfg_file)
        assert presets["with-headers"].extra_headers == (
            ("User-Agent", "custom-ua/1.0"),
            ("X-Custom-Header", "value-1"),
        )
        assert presets["null-headers"].extra_headers == ()

    @pytest.mark.parametrize(
        ("yaml_headers", "exc_type"),
        [
            ('["not", "a", "mapping"]', TypeError),
            ('"just-a-string"', TypeError),
            ('{"": "value"}', ValueError),
            ('{"   ": "value"}', ValueError),
            ('{123: "value"}', TypeError),
            ('{"X-Test": 123}', TypeError),
            ('{"X-Test": true}', TypeError),
        ],
    )
    def test_raises_on_invalid_extra_headers_in_yaml(
        self, tmp_path: Path, yaml_headers: str, exc_type: type[Exception]
    ) -> None:
        cfg_file = tmp_path / "bad_headers.yaml"
        cfg_file.write_text(
            f"""\
agents:
  bad-bot:
    provider: openai_compat
    model: test-model
    extra_headers: {yaml_headers}
""",
            encoding="utf-8",
        )
        with pytest.raises(exc_type, match="extra_headers"):
            load_presets(cfg_file)


class TestPresetAvailability:
    def test_is_preset_available_checks_env_var(self) -> None:
        openai_cfg = LLMAgentConfig(
            name="gpt", provider="openai", model="gpt-4o-mini", api_key_env="OPENAI_API_KEY"
        )
        local_cfg = LLMAgentConfig(
            name="local",
            provider="openai_compat",
            model="qwen2.5:14b",
            api_key_env=None,
            base_url="http://localhost:11434/v1",
        )

        assert is_preset_available(local_cfg, environ={}) is True
        assert is_preset_available(openai_cfg, environ={}) is False
        assert is_preset_available(openai_cfg, environ={"OPENAI_API_KEY": "   "}) is False
        assert is_preset_available(openai_cfg, environ={"OPENAI_API_KEY": "sk-test"}) is True

    def test_list_available_presets_filters_by_environ(self) -> None:
        assert list_available_presets(environ={}) == ["ollama-qwen"]
        available = list_available_presets(
            environ={"OPENAI_API_KEY": "sk-1", "GEMINI_API_KEY": "gm-1"}
        )
        assert available == ["gpt-4o-mini", "gemini-flash", "ollama-qwen"]


class TestParseLLMSpec:
    def test_default_api_key_env_mapping(self) -> None:
        assert DEFAULT_API_KEY_ENV == {
            "openai": "OPENAI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "openai_compat": None,
        }

    @pytest.mark.parametrize(
        ("spec", "expected_provider", "expected_model", "expected_env"),
        [
            ("llm:openai/gpt-4o-mini", "openai", "gpt-4o-mini", "OPENAI_API_KEY"),
            ("llm:gemini/gemini-2.5-flash", "gemini", "gemini-2.5-flash", "GEMINI_API_KEY"),
            (
                "llm:anthropic/claude-sonnet-4-20250514",
                "anthropic",
                "claude-sonnet-4-20250514",
                "ANTHROPIC_API_KEY",
            ),
            ("llm:openai_compat/qwen2.5:14b", "openai_compat", "qwen2.5:14b", None),
            (
                "llm:openai_compat/anthropic/claude-3.5-sonnet",
                "openai_compat",
                "anthropic/claude-3.5-sonnet",
                None,
            ),
        ],
    )
    def test_parses_valid_ad_hoc_specs(
        self,
        spec: str,
        expected_provider: str,
        expected_model: str,
        expected_env: str | None,
    ) -> None:
        cfg = parse_llm_spec(spec)
        assert cfg.name == spec
        assert cfg.provider == expected_provider
        assert cfg.model == expected_model
        assert cfg.api_key_env == expected_env

    @pytest.mark.parametrize(
        "bad_spec",
        [
            "openai/gpt-4o-mini",
            "llm:",
            "llm:openai",
            "llm:openai/",
            "llm:/gpt-4o-mini",
            "llm:unknown/model",
        ],
    )
    def test_rejects_invalid_specs(self, bad_spec: str) -> None:
        with pytest.raises(ValueError):
            parse_llm_spec(bad_spec)


class TestResolveAndBuild:
    def test_resolve_agent_config_returns_none_for_non_llm_specs(self) -> None:
        assert resolve_agent_config("random") is None
        assert resolve_agent_config("cfr_v1") is None

    def test_resolve_agent_config_resolves_preset_and_ad_hoc_spec(self) -> None:
        preset = resolve_agent_config("gpt-4o-mini")
        assert preset is not None
        assert preset.provider == "openai"
        assert preset.model == "gpt-4o-mini"

        adhoc = resolve_agent_config("llm:gemini/gemini-2.5-flash")
        assert adhoc is not None
        assert adhoc.provider == "gemini"
        assert adhoc.model == "gemini-2.5-flash"

    def test_build_provider_for_all_four_providers(self) -> None:
        env = {
            "OPENAI_API_KEY": "sk-openai",
            "ANTHROPIC_API_KEY": "sk-anthropic",
            "GEMINI_API_KEY": "gm-key",
        }
        presets = load_presets()

        p_openai = build_provider(presets["gpt-4o-mini"], environ=env)
        p_anthropic = build_provider(presets["claude-sonnet"], environ=env)
        p_gemini = build_provider(presets["gemini-flash"], environ=env)
        p_ollama = build_provider(presets["ollama-qwen"], environ={})

        assert isinstance(p_openai, OpenAICompatAdapter)
        assert isinstance(p_anthropic, AnthropicAdapter)
        assert isinstance(p_gemini, GeminiAdapter)
        assert isinstance(p_ollama, OpenAICompatAdapter)

        p_openai.close()
        p_anthropic.close()
        p_gemini.close()
        p_ollama.close()

    def test_build_provider_raises_fatal_error_when_api_key_missing(self) -> None:
        presets = load_presets()
        with pytest.raises(FatalProviderError, match="OPENAI_API_KEY"):
            build_provider(presets["gpt-4o-mini"], environ={})
        with pytest.raises(FatalProviderError, match="ANTHROPIC_API_KEY"):
            build_provider(presets["claude-sonnet"], environ={})
        with pytest.raises(FatalProviderError, match="GEMINI_API_KEY"):
            build_provider(presets["gemini-flash"], environ={})

    def test_create_llm_agent_applies_max_calls_and_seed(self) -> None:
        traces: list[dict[str, object]] = []
        agent = create_llm_agent(
            "gpt-4o-mini",
            environ={"OPENAI_API_KEY": "sk-test"},
            max_calls=25,
            seed=42,
            on_turn=traces.append,
        )
        assert isinstance(agent, LLMAgent)
        assert agent.config.name == "gpt-4o-mini"
        assert agent.config.max_calls == 25
        assert agent.last_turn_trace is None

    def test_build_provider_passes_extra_headers_to_openai_compat(self) -> None:
        cfg = LLMAgentConfig(
            name="custom-compat",
            provider="openai_compat",
            model="test-model",
            base_url="https://api.example.com/v1",
            extra_headers=(("User-Agent", "custom/9.9"), ("X-Trace", "1")),
        )
        provider = build_provider(cfg, environ={})
        try:
            assert isinstance(provider, OpenAICompatAdapter)
            assert provider._extra_headers == {"User-Agent": "custom/9.9", "X-Trace": "1"}
        finally:
            provider.close()

    def test_create_llm_agent_raises_on_unknown_spec(self) -> None:
        with pytest.raises(ValueError, match="Unknown LLM agent"):
            create_llm_agent("not-an-llm-agent", environ={})
