"""YAML preset registry, ad-hoc llm:<provider>/<model> parser, and agent factory."""

import dataclasses
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import DEFAULT_MAX_TOKENS, LLMAgentConfig
from truco_bot.agents.llm.port import FatalProviderError, LLMProvider
from truco_bot.agents.llm.providers import AnthropicAdapter, GeminiAdapter, OpenAICompatAdapter

ProviderName = Literal["openai", "anthropic", "gemini", "openai_compat"]

DEFAULT_CONFIG_PATH: Path = Path(__file__).resolve().parents[3] / "configs" / "llm_agents.yaml"

DEFAULT_API_KEY_ENV: dict[str, str | None] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openai_compat": None,
}

_VALID_PROVIDERS: frozenset[str] = frozenset(DEFAULT_API_KEY_ENV.keys())


def _validate_provider(raw: object, *, context: str) -> ProviderName:
    if not isinstance(raw, str) or raw not in _VALID_PROVIDERS:
        raise ValueError(
            f"Unsupported provider {raw!r} in {context}; "
            f"expected one of {sorted(_VALID_PROVIDERS)}."
        )
    return cast(ProviderName, raw)


def _parse_extra_headers(raw: object, *, context: str) -> tuple[tuple[str, str], ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise TypeError(f"{context} 'extra_headers' must be a mapping or null")
    parsed: list[tuple[str, str]] = []
    for key, value in raw.items():
        if not isinstance(key, str):
            raise TypeError(f"{context} 'extra_headers' keys must be strings")
        if not key.strip():
            raise ValueError(f"{context} 'extra_headers' keys must be non-empty strings")
        if not isinstance(value, str):
            raise TypeError(f"{context} 'extra_headers' value for {key!r} must be a string")
        parsed.append((key, value))
    return tuple(sorted(parsed))


def load_presets(config_path: Path | None = None) -> dict[str, LLMAgentConfig]:
    """Load named LLM agent presets from a YAML file."""
    path = DEFAULT_CONFIG_PATH if config_path is None else config_path
    if not path.is_file():
        if config_path is None:
            return {}
        raise FileNotFoundError(f"LLM agent config file not found: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw_data is None:
        return {}
    if not isinstance(raw_data, dict):
        raise TypeError(f"Expected a YAML mapping in {path}")

    agents_section = raw_data.get("agents", {})
    if not isinstance(agents_section, dict):
        raise TypeError(f"Expected 'agents' to be a mapping in {path}")

    presets: dict[str, LLMAgentConfig] = {}
    for name, entry in agents_section.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            raise TypeError(f"Invalid agent entry {name!r} in {path}")

        provider = _validate_provider(entry.get("provider"), context=f"preset {name!r}")
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"Preset {name!r} missing non-empty 'model' string")

        api_key_env = entry.get("api_key_env", DEFAULT_API_KEY_ENV[provider])
        if api_key_env is not None and not isinstance(api_key_env, str):
            raise ValueError(f"Preset {name!r} 'api_key_env' must be a string or null")

        reasoning_effort = entry.get("reasoning_effort")
        if reasoning_effort is not None:
            if not isinstance(reasoning_effort, str) or not reasoning_effort.strip():
                raise ValueError(
                    f"Preset {name!r} 'reasoning_effort' must be a non-empty string or null"
                )
            reasoning_effort = reasoning_effort.strip()

        downgrade_reasoning = entry.get("downgrade_reasoning_on_truncation", True)
        if not isinstance(downgrade_reasoning, bool):
            raise TypeError(
                f"Preset {name!r} 'downgrade_reasoning_on_truncation' must be a boolean"
            )

        raw_temperature = entry.get("temperature", 0.2)
        temperature = None if raw_temperature is None else float(raw_temperature)
        extra_headers = _parse_extra_headers(
            entry.get("extra_headers"),
            context=f"Preset {name!r}",
        )

        presets[name] = LLMAgentConfig(
            name=name,
            provider=provider,
            model=model,
            api_key_env=api_key_env,
            base_url=entry.get("base_url"),
            temperature=temperature,
            max_tokens=int(entry.get("max_tokens", DEFAULT_MAX_TOKENS)),
            timeout_s=float(entry.get("timeout_s", 30.0)),
            max_retries=int(entry.get("max_retries", 2)),
            max_calls=int(entry["max_calls"]) if entry.get("max_calls") is not None else None,
            reasoning_effort=reasoning_effort,
            downgrade_reasoning_on_truncation=downgrade_reasoning,
            extra_headers=extra_headers,
        )

    return presets


def is_preset_available(
    config: LLMAgentConfig,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Return True if a preset requires no API key or its env var is non-empty."""
    if config.api_key_env is None:
        return True
    env = os.environ if environ is None else environ
    return bool(env.get(config.api_key_env, "").strip())


def list_available_presets(
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
) -> list[str]:
    """Return names of YAML presets whose required credentials are currently available."""
    presets = load_presets(config_path=config_path)
    return [name for name, cfg in presets.items() if is_preset_available(cfg, environ=environ)]


def parse_llm_spec(spec: str) -> LLMAgentConfig:
    """Parse an ad-hoc `llm:<provider>/<model>` spec into an LLMAgentConfig."""
    if not spec.startswith("llm:"):
        raise ValueError(f"LLM spec must start with 'llm:': {spec!r}")

    remainder = spec[len("llm:") :]
    if "/" not in remainder:
        raise ValueError(f"LLM spec must have format 'llm:<provider>/<model>': {spec!r}")

    raw_provider, model = remainder.split("/", 1)
    provider = _validate_provider(raw_provider, context=f"spec {spec!r}")
    if not model.strip():
        raise ValueError(f"LLM spec missing model name: {spec!r}")

    return LLMAgentConfig(
        name=spec,
        provider=provider,
        model=model,
        api_key_env=DEFAULT_API_KEY_ENV[provider],
    )


def resolve_agent_config(
    spec: str,
    config_path: Path | None = None,
) -> LLMAgentConfig | None:
    """Resolve an `llm:` spec or YAML preset name, or return None if not an LLM spec."""
    if spec.startswith("llm:"):
        return parse_llm_spec(spec)
    presets = load_presets(config_path=config_path)
    return presets.get(spec)


def build_provider(
    config: LLMAgentConfig,
    environ: Mapping[str, str] | None = None,
) -> LLMProvider:
    """Instantiate the matching HTTP provider adapter for the given config."""
    env = os.environ if environ is None else environ

    api_key: str | None = None
    if config.api_key_env is not None:
        api_key = env.get(config.api_key_env, "").strip()
        if not api_key:
            raise FatalProviderError(
                f"Missing required API key environment variable: {config.api_key_env}"
            )

    extra_headers = dict(config.extra_headers) if config.extra_headers else None

    if config.provider == "openai":
        return OpenAICompatAdapter(
            base_url=config.base_url or "https://api.openai.com/v1",
            api_key=api_key,
            extra_headers=extra_headers,
        )
    if config.provider == "openai_compat":
        base_url = (
            config.base_url
            or env.get("OPENAI_COMPAT_BASE_URL")
            or "http://localhost:11434/v1"
        )
        return OpenAICompatAdapter(
            base_url=base_url,
            api_key=api_key,
            extra_headers=extra_headers,
        )
    if config.provider == "anthropic":
        if not api_key:
            raise FatalProviderError("Anthropic provider requires an API key.")
        return AnthropicAdapter(
            api_key=api_key,
            base_url=config.base_url or "https://api.anthropic.com",
        )
    if config.provider == "gemini":
        if not api_key:
            raise FatalProviderError("Gemini provider requires an API key.")
        return GeminiAdapter(
            api_key=api_key,
            base_url=config.base_url or "https://generativelanguage.googleapis.com",
        )

    raise ValueError(f"Unsupported provider: {config.provider!r}")


def create_llm_agent(
    spec: str,
    *,
    config_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    max_calls: int | None = None,
    seed: int | None = None,
    on_turn: Callable[[dict[str, Any]], None] | None = None,
) -> LLMAgent:
    """Resolve a preset or ad-hoc spec and build a ready-to-use LLMAgent."""
    config = resolve_agent_config(spec, config_path=config_path)
    if config is None:
        raise ValueError(f"Unknown LLM agent spec or preset: {spec!r}")
    if max_calls is not None:
        config = dataclasses.replace(config, max_calls=max_calls)
    provider = build_provider(config, environ=environ)
    return LLMAgent(config=config, provider=provider, seed=seed, on_turn=on_turn)
