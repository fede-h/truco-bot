"""Tests for Phase 6: Web server & UI integration with LLM agents."""

import json
import threading
import time
from typing import Any

import pytest
from starlette.testclient import TestClient

from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import LLMAgentConfig, MatchContext
from truco_bot.agents.llm.port import LLMProvider, LLMRequest, LLMResponse
from truco_bot.core.actions import Action
from truco_bot.core.state import GameState
from truco_bot.server.app import app
from truco_bot.server.controller import MatchSession, discover_agents, instantiate_agent


class _ScriptedProvider(LLMProvider):
    """Deterministic in-memory LLMProvider for zero-HTTP server tests."""

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        error: Exception | None = None,
        reasoning_prefix: str = "Plan",
    ) -> None:
        self.delay_s = delay_s
        self.error = error
        self.reasoning_prefix = reasoning_prefix
        self.calls: list[LLMRequest] = []
        self.thread_ids: list[int] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        self.thread_ids.append(threading.get_ident())
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.error is not None:
            raise self.error

        # Extract the first legal action listed in the user prompt.
        user_text = request.messages[-1].content
        chosen = "IR_AL_MAZO"
        for line in user_text.splitlines():
            stripped = line.strip()
            if stripped.startswith("- "):
                token = stripped[2:].split(" ", 1)[0].strip()
                if token in Action.__members__:
                    chosen = token
                    break

        payload = json.dumps(
            {
                "action": chosen,
                "reasoning": f"{self.reasoning_prefix} #{len(self.calls)}: choose {chosen}",
            }
        )
        return LLMResponse(
            content=payload,
            input_tokens=42,
            output_tokens=16,
            latency_ms=5.0,
            raw_model=request.model,
        )


def _make_fake_llm_agent(
    *,
    name: str = "fake-llm",
    delay_s: float = 0.0,
    error: Exception | None = None,
    seed: int = 42,
) -> tuple[LLMAgent, _ScriptedProvider]:
    provider = _ScriptedProvider(delay_s=delay_s, error=error)
    config = LLMAgentConfig(
        name=name,
        provider="openai_compat",
        model="fake-model",
        api_key_env=None,
        base_url="http://localhost:11434/v1",
        max_retries=0,
    )
    agent = LLMAgent(config=config, provider=provider, seed=seed)
    return agent, provider


class TestLLMAgentDiscoveryAndInstantiation:
    """Slice 1: /agents discovery and instantiate_agent for LLM presets & specs."""

    def test_get_agents_includes_local_preset_and_filters_cloud_by_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        client = TestClient(app)
        res = client.get("/agents")
        assert res.status_code == 200
        agents = res.json()["agents"]

        assert agents[:3] == ["random", "heuristic", "equity"]
        assert "ollama-qwen" in agents
        assert "gpt-4o-mini" not in agents
        assert "claude-sonnet" not in agents
        assert "gemini-flash" not in agents

        # Setting OPENAI_API_KEY exposes gpt-4o-mini only.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
        res2 = client.get("/agents")
        assert res2.status_code == 200
        agents2 = res2.json()["agents"]

        assert "ollama-qwen" in agents2
        assert "gpt-4o-mini" in agents2
        assert "claude-sonnet" not in agents2
        assert "gemini-flash" not in agents2

    def test_discover_agents_includes_llm_presets_even_without_models_dir(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)

        agents = discover_agents(models_dir=tmp_path / "nonexistent")
        assert agents[:3] == ["random", "heuristic", "equity"]
        assert "ollama-qwen" in agents

    def test_instantiate_agent_supports_yaml_preset_and_llm_spec(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent = instantiate_agent("ollama-qwen", seed=7)
        assert isinstance(agent, LLMAgent)
        assert agent.config.name == "ollama-qwen"

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-456")
        adhoc = instantiate_agent("llm:openai/gpt-4o-mini", seed=9)
        assert isinstance(adhoc, LLMAgent)
        assert adhoc.config.provider == "openai"
        assert adhoc.config.model == "gpt-4o-mini"


class _SpyLLMAgent(LLMAgent):
    """LLMAgent subclass that records received MatchContexts and reset() calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.received_contexts: list[MatchContext | None] = []
        self.reset_count: int = 0

    def act_from_state(
        self,
        state: GameState,
        match_context: MatchContext | None = None,
    ) -> Action:
        self.received_contexts.append(match_context)
        return super().act_from_state(state, match_context=match_context)

    def reset(self) -> None:
        self.reset_count += 1
        super().reset()


class TestMatchSessionLLMIntegration:
    """Slice 2: MatchContext, public-only HandSummary, reset(), and post-hand reasoning."""

    def test_match_context_hand_summary_and_reset_across_hands(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        provider = _ScriptedProvider(reasoning_prefix="HandTrace")
        config = LLMAgentConfig(
            name="spy-llm",
            provider="openai_compat",
            model="fake-model",
            max_retries=0,
        )
        spy_agent = _SpyLLMAgent(config=config, provider=provider, seed=42)

        monkeypatch.setattr(
            "truco_bot.server.controller.instantiate_agent",
            lambda name, seed=None: spy_agent,
        )

        session = MatchSession(
            mode="human_vs_bot",
            bot_name="spy-llm",
            target_score=30,
            simulate_delay=False,
            seed=42,
        )

        # Capture human's unplayed cards before finishing hand 0
        hand0_p0_cards = list(session.match.current_hand.hands[0])
        assert session.active_player == 0

        # Human plays card 0 -> bot responds (mid-hand!)
        session.step_action(Action.PLAY_CARD_0)
        assert len(spy_agent.received_contexts) >= 1
        ctx0 = spy_agent.received_contexts[0]
        assert ctx0 is not None
        assert ctx0.target_score == 30
        assert ctx0.hand_number == 1
        assert ctx0.match_score_p0 == 0
        assert ctx0.match_score_p1 == 0
        assert ctx0.history == ()

        # Mid-hand: bot already has reasoning internally, but session MUST NOT expose it!
        if not session.is_hand_done:
            assert len(spy_agent.hand_reasoning) >= 1
            assert session.last_hand_reasoning == []

        # Finish hand 0 by folding if still active
        if not session.is_hand_done:
            unplayed_p0_cards = list(session.match.current_hand.hands[0])
            session.step_action(Action.IR_AL_MAZO)
        else:
            unplayed_p0_cards = hand0_p0_cards[1:]

        assert session.is_hand_done is True

        # Hand-over: last_hand_reasoning is now exposed!
        reasoning = session.last_hand_reasoning
        assert len(reasoning) >= 1
        assert all({"trick", "action", "reasoning"} <= set(entry.keys()) for entry in reasoning)
        assert "HandTrace" in reasoning[0]["reasoning"]

        # HandSummary recorded for hand 1, with ZERO private-card leakage!
        assert len(session.hand_history) == 1
        summary = session.hand_history[0]
        assert summary.hand_number == 1
        assert summary.mano == 0
        assert summary.winner in (0, 1)
        assert summary.score_after_p0 == session.match.state.match_score_p0
        assert summary.score_after_p1 == session.match.state.match_score_p1
        assert summary.points_delta_p0 + summary.points_delta_p1 >= 1

        summary_text = f"{summary.envido_summary} | {summary.truco_summary}"
        for card in unplayed_p0_cards:
            assert str(card) not in summary_text, (
                f"Unplayed human card {card} leaked into HandSummary: {summary_text}"
            )

        # Start hand 1 (bot is mano -> agent.reset() called BEFORE bot acts!)
        resets_before = spy_agent.reset_count
        session.next_hand()
        assert spy_agent.reset_count == resets_before + 1

        # Bot acted as mano in hand 1 with MatchContext containing hand 1's summary!
        ctx1 = spy_agent.received_contexts[-1]
        assert ctx1 is not None
        assert ctx1.hand_number == 2
        assert len(ctx1.history) == 1
        assert ctx1.history[0] == summary

        # Mid-hand of hand 2: last_hand_reasoning is empty again!
        if not session.is_hand_done:
            assert session.last_hand_reasoning == []

        # Also verify the prompt sent to the LLM in hand 2 contains no unplayed card from hand 1
        last_prompt = provider.calls[-1].messages[-1].content
        assert "Recent hands (last 1):" in last_prompt
        for card in unplayed_p0_cards:
            # Only check cards not coincidentally dealt to the bot in hand 2
            if card not in session.match.current_hand.hands[1]:
                assert str(card) not in last_prompt


class TestWebSocketLLMProtocol:
    """Slice 3: Non-blocking WS /play, bot_thinking events, and post-hand bot_reasoning."""

    def test_ws_emits_bot_thinking_and_zero_mid_hand_reasoning_leakage(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agent, _provider = _make_fake_llm_agent(name="fake-llm")
        monkeypatch.setattr(
            "truco_bot.server.controller.instantiate_agent",
            lambda name, seed=None: agent,
        )

        client = TestClient(app)
        with client.websocket_connect("/play") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "mode": "human_vs_bot",
                    "bot": "fake-llm",
                    "target_score": 30,
                    "simulate_delay": False,
                    "seed": 42,
                }
            )
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"
            assert not init_msg.get("bot_reasoning")

            # Human plays card 0 -> bot responds
            ws.send_json({"type": "action", "action": "PLAY_CARD_0"})
            msg1 = ws.receive_json()
            msg2 = ws.receive_json()
            msg3 = ws.receive_json()

            assert msg1 == {"type": "bot_thinking", "thinking": True}
            assert msg2 == {"type": "bot_thinking", "thinking": False}
            assert msg3["type"] == "state"

            # Mid-hand: ZERO reasoning leakage!
            assert msg3["state"]["is_hand_done"] is False
            assert "bot_reasoning" not in msg3 or msg3["bot_reasoning"] == []

            # Human folds -> hand ends, post-hand payload includes bot_reasoning!
            ws.send_json({"type": "action", "action": "IR_AL_MAZO"})
            hand_over = ws.receive_json()
            assert hand_over["type"] == "state"
            assert hand_over["state"]["is_hand_done"] is True
            assert "bot_reasoning" in hand_over
            assert len(hand_over["bot_reasoning"]) >= 1
            first_entry = hand_over["bot_reasoning"][0]
            assert {"trick", "action", "reasoning"} <= set(first_entry.keys())
            assert "Plan #" in first_entry["reasoning"]

            # Next hand: bot is mano -> bot_thinking emitted, and mid-hand reasoning is cleared!
            ws.send_json({"type": "next_hand"})
            nh1 = ws.receive_json()
            nh2 = ws.receive_json()
            nh3 = ws.receive_json()
            assert nh1 == {"type": "bot_thinking", "thinking": True}
            assert nh2 == {"type": "bot_thinking", "thinking": False}
            assert nh3["type"] == "state"
            assert nh3["state"]["hand_index"] == 1
            if not nh3["state"]["is_hand_done"]:
                assert "bot_reasoning" not in nh3 or nh3["bot_reasoning"] == []

    def test_ws_bot_turn_runs_off_event_loop_thread_via_to_thread(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import asyncio

        agent, provider = _make_fake_llm_agent(name="slow-llm", delay_s=0.02)
        monkeypatch.setattr(
            "truco_bot.server.controller.instantiate_agent",
            lambda name, seed=None: agent,
        )

        to_thread_calls: list[Any] = []
        orig_to_thread = asyncio.to_thread

        async def _spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
            to_thread_calls.append(func)
            return await orig_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(asyncio, "to_thread", _spy_to_thread)

        client = TestClient(app)
        with client.websocket_connect("/play") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "mode": "bot_vs_bot",
                    "bot": "slow-llm",
                    "bot_1": "slow-llm",
                    "target_score": 15,
                    "simulate_delay": False,
                    "seed": 42,
                }
            )
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"

            ws.send_json({"type": "step_bot"})
            t_start = ws.receive_json()
            t_end = ws.receive_json()
            state_msg = ws.receive_json()

            assert t_start == {"type": "bot_thinking", "thinking": True}
            assert t_end == {"type": "bot_thinking", "thinking": False}
            assert state_msg["type"] in ("state", "match_over")
            assert len(provider.calls) == 1
            assert any(getattr(fn, "__name__", "") == "step_bot" for fn in to_thread_calls)

    def test_ws_emits_bot_thinking_false_even_on_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from truco_bot.agents.llm.port import BudgetExceededError

        agent, _provider = _make_fake_llm_agent(name="err-llm")
        # Force an error during act_from_state (e.g. BudgetExceededError)
        monkeypatch.setattr(
            agent,
            "act_from_state",
            lambda state, match_context=None: (_ for _ in ()).throw(
                BudgetExceededError("budget cap hit")
            ),
        )
        monkeypatch.setattr(
            "truco_bot.server.controller.instantiate_agent",
            lambda name, seed=None: agent,
        )

        client = TestClient(app)
        with client.websocket_connect("/play") as ws:
            ws.send_json(
                {
                    "type": "start",
                    "mode": "human_vs_bot",
                    "bot": "err-llm",
                    "target_score": 30,
                    "simulate_delay": False,
                    "seed": 42,
                }
            )
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"

            ws.send_json({"type": "action", "action": "PLAY_CARD_0"})
            m1 = ws.receive_json()
            m2 = ws.receive_json()
            m3 = ws.receive_json()

            assert m1 == {"type": "bot_thinking", "thinking": True}
            assert m2 == {"type": "bot_thinking", "thinking": False}
            assert m3["type"] == "error"
            assert "budget cap hit" in m3["message"]


class TestStaticUILLMIntegration:
    """Slice 4: Retro UI hooks for bot_thinking indicator and post-hand Bot Reasoning panel."""

    def test_static_ui_has_bot_thinking_and_collapsible_reasoning_panel(self) -> None:
        client = TestClient(app)
        html = client.get("/").text
        js = client.get("/static/game.js").text
        css = client.get("/static/style.css").text

        # HTML: thinking indicator + collapsible <details> panel
        assert 'id="bot-thinking"' in html
        assert "Bot is thinking..." in html
        assert "<details" in html
        assert "Bot Reasoning (Last Hand)" in html
        assert 'id="bot-reasoning-panel"' in html

        # JS: handles bot_thinking event, renders bot_reasoning only on hand-over, clears on next hand
        assert "bot_thinking" in js
        assert "bot_reasoning" in js
        assert "bot-thinking" in js
        assert "bot-reasoning-panel" in js

        # CSS: styles for thinking indicator and reasoning panel
        assert ".bot-thinking" in css
        assert ".reasoning-panel" in css



