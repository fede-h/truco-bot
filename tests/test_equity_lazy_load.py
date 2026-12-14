import importlib

import pytest

import truco_bot.agents.baselines.equity as equity_mod


def test_equity_module_imports_without_lookup_file(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Importing equity.py must succeed even when equity.pkl does not exist on disk."""
    missing = tmp_path / "missing_equity.pkl"
    monkeypatch.setattr(equity_mod, "_EQUITY_LOOKUP_PATH", missing)
    monkeypatch.setattr(equity_mod, "_equity_lookup", None)

    importlib.reload(equity_mod)
    assert equity_mod.EquityAgent is not None


def test_equity_agent_accepts_injected_lookup() -> None:
    agent = equity_mod.EquityAgent(lookup={})
    assert agent._lookup == {}
