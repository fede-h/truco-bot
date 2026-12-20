import pytest

from truco_bot.agents.llm.providers import OpenAICompatAdapter
from truco_bot.agents.llm.registry import build_provider, is_preset_available, load_presets
from truco_bot.eval.match_tournament import PRICING_TABLE, ModelPricing, estimate_cost_usd

_OPENCODE_GO_BASE_URL = "https://opencode.ai/inference/go/openai/v1"


@pytest.mark.parametrize(
    ("preset_name", "expected_model", "expected_temp", "expected_effort"),
    [
        ("ocgo-beam-contributor", "beam-contributor", 0.2, "medium"),
        ("ocgo-muse-ember-1.1-free", "muse-ember-1.1-free", 0.2, "medium"),
        ("ocgo-subq-savant-1.4-free", "subq-savant-1.4-free", None, "low"),
        ("ocgo-iceman-contributor-free", "iceman-contributor-free", 0.2, None),
    ],
)
def test_opencode_go_presets_and_pricing(
    preset_name: str,
    expected_model: str,
    expected_temp: float | None,
    expected_effort: str | None,
) -> None:
    presets = load_presets()
    assert preset_name in presets

    cfg = presets[preset_name]
    assert cfg.provider == "openai_compat"
    assert cfg.model == expected_model
    assert cfg.base_url == _OPENCODE_GO_BASE_URL
    assert cfg.api_key_env == "OPENCODE_API_KEY"
    assert cfg.temperature == expected_temp
    assert cfg.reasoning_effort == expected_effort
    assert cfg.timeout_s == 120.0

    assert is_preset_available(cfg, environ={}) is False
    assert is_preset_available(cfg, environ={"OPENCODE_API_KEY": "oc-test"}) is True

    provider = build_provider(cfg, environ={"OPENCODE_API_KEY": "oc-test"})
    try:
        assert isinstance(provider, OpenAICompatAdapter)
        assert provider._opencode_session_id is not None
    finally:
        provider.close()

    assert PRICING_TABLE[expected_model] == ModelPricing(0.0, 0.0, 0.0)
    assert estimate_cost_usd(expected_model, 1_000_000, 500_000, 250_000) == 0.0
