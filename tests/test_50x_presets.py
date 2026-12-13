from pathlib import Path
import yaml
from truco_bot.agents.llm.registry import load_presets, DEFAULT_CONFIG_PATH

def test_50x_presets_and_gitignore() -> None:
    presets = load_presets()
    expected_presets = [
        "50x-qwen3.8-27b",
        "50x-qwen3.8-27b-bf16",
        "50x-deepseek-v4.1-flash",
        "50x-glm-5.3-flash",
        "50x-glm-5.3",
    ]
    
    raw_data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    agents_raw = raw_data["agents"]

    for name in expected_presets:
        assert name in presets, f"Preset {name} missing from loaded presets"
        assert name in agents_raw, f"Preset {name} missing from raw yaml"
        
        cfg = presets[name]
        raw_cfg = agents_raw[name]

        assert cfg.provider == "openai_compat"
        assert cfg.api_key_env == "FIFTYX_API_KEY"
        assert cfg.base_url == "https://api.ai.50x.energy/v1"
        assert cfg.temperature == 0.2
        assert cfg.timeout_s == 120.0
        
        assert raw_cfg.get("reasoning_effort") == "medium"
        if hasattr(cfg, "reasoning_effort"):
            assert getattr(cfg, "reasoning_effort") == "medium"

    gitignore_path = DEFAULT_CONFIG_PATH.parent.parent / ".gitignore"
    gitignore_content = gitignore_path.read_text(encoding="utf-8")
    assert ".env" in gitignore_content
    assert ".env.*" in gitignore_content
    assert "!.env.example" in gitignore_content
