"""Unit tests for the full-visibility triangular match tournament harness."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from scripts.run_llm_tournament import main as cli_main
from truco_bot.agents.base import Agent
from truco_bot.agents.baselines.heuristic import HeuristicAgent
from truco_bot.agents.baselines.random import RandomAgent
from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import LLMAgentConfig, MatchContext
from truco_bot.agents.llm.port import LLMRequest, LLMResponse
from truco_bot.core.actions import Action
from truco_bot.core.state import GameState, get_legal_actions
from truco_bot.eval.match_tournament import (
    PRICING_TABLE,
    ModelPricing,
    TournamentConfig,
    estimate_cost_usd,
    run_match_tournament,
)

REQUIRED_TURN_FIELDS = {
    "match_id",
    "pair",
    "match_seed",
    "hand_number",
    "turn_in_hand",
    "trick",
    "active_player",
    "agent_name",
    "opponent_name",
    "model",
    "served_model",
    "reasoning_effort",
    "match_score_self",
    "match_score_opp",
    "is_mano",
    "hand_cards",
    "hand_ranks",
    "envido_value",
    "truco_level",
    "pending_envido",
    "pending_truco",
    "envido_chain",
    "legal_actions",
    "chosen_action",
    "is_bluff_truco",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "latency_ms",
    "attempts",
    "retries",
    "fallback_used",
    "fallback_reason",
    "finish_reason",
    "parse_errors",
    "provider_errors",
    "parsed_reasoning",
    "reasoning_content_chars",
    "estimated_cost_usd",
    "timestamp_utc",
}

REQUIRED_HAND_FIELDS = {
    "match_id",
    "pair",
    "hand_number",
    "mano_agent",
    "agent_p0",
    "agent_p1",
    "dealt_cards_p0",
    "dealt_cards_p1",
    "envido_value_p0",
    "envido_value_p1",
    "envido_called",
    "envido_chain",
    "envido_accepted",
    "envido_pts_p0",
    "envido_pts_p1",
    "truco_level",
    "truco_caller_agent",
    "truco_declined",
    "mazo_agent",
    "hand_winner_agent",
    "truco_pts_won",
    "total_pts_p0",
    "total_pts_p1",
    "score_after_p0",
    "score_after_p1",
    "tricks_played",
    "turns_count",
    "duration_s",
    "timestamp_utc",
}

REQUIRED_MATCH_FIELDS = {
    "match_id",
    "pair",
    "pair_index",
    "mirror_slot",
    "seed",
    "target_score",
    "agent_p0",
    "agent_p1",
    "winner",
    "score_p0",
    "score_p1",
    "margin",
    "hands_played",
    "turns_played",
    "duration_s",
    "agent_stats",
    "total_cost_usd",
    "timestamp_utc",
}

REQUIRED_MATCH_AGENT_STAT_FIELDS = {
    "calls",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "retries",
    "fallbacks",
    "parse_errors",
    "provider_errors",
    "mean_latency_ms",
    "estimated_cost_usd",
}

REQUIRED_STATUS_FIELDS = {
    "state",
    "started_at_utc",
    "updated_at_utc",
    "total_scheduled_matches",
    "completed_matches",
    "in_progress_matches",
    "total_hands",
    "total_turns",
    "total_estimated_cost_usd",
    "max_usd",
    "standings",
    "health",
}


@dataclass(frozen=True, slots=True)
class DummyLLMConfig:
    name: str
    model: str
    reasoning_effort: str = "medium"
    max_calls: int | None = None


@dataclass(frozen=True, slots=True)
class DummyTurnTrace:
    model: str
    served_model: str
    reasoning_effort: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    latency_ms: float
    attempts: int
    retries: int
    fallback_used: bool
    fallback_reason: str | None
    finish_reason: str
    parse_errors: int
    provider_errors: int
    parsed_reasoning: str
    reasoning_content_chars: int


class DummyLLMAgent(Agent):
    """Fast mock LLMAgent exposing act_from_state, config, and last_turn_trace."""

    def __init__(
        self,
        name: str = "mock_llm",
        model: str = "zai-org/GLM-5.3",
        seed: int = 0,
        input_tokens: int = 1200,
        cached_tokens: int = 400,
        output_tokens: int = 250,
        force_bluff: bool = False,
        stop_file_after_hand: tuple[Path, int] | None = None,
        shared_contexts_log: list[MatchContext | None] | None = None,
    ) -> None:
        self.config = DummyLLMConfig(name=name, model=model, reasoning_effort="medium")
        self._rng = random.Random(seed)
        self._input_tokens = input_tokens
        self._cached_tokens = cached_tokens
        self._output_tokens = output_tokens
        self._force_bluff = force_bluff
        self._stop_file_after_hand = stop_file_after_hand
        self._shared_contexts_log = shared_contexts_log
        self.received_contexts: list[MatchContext | None] = []
        self.last_turn_trace: DummyTurnTrace | None = None
        self._turn_counter = 0

    def act(self, obs: tuple[int, ...], mask: list[bool]) -> Action:
        raise NotImplementedError("Use act_from_state")

    def act_from_state(
        self,
        state: GameState,
        match_context: MatchContext | None = None,
    ) -> Action:
        self._turn_counter += 1
        self.received_contexts.append(match_context)
        if self._shared_contexts_log is not None:
            self._shared_contexts_log.append(match_context)

        if self._stop_file_after_hand is not None and match_context is not None:
            stop_path, trigger_hand = self._stop_file_after_hand
            if match_context.hand_number >= trigger_hand and not stop_path.exists():
                stop_path.write_text("stop\n", encoding="utf-8")

        legal = get_legal_actions(state)
        if self._force_bluff and Action.TRUCO in legal:
            chosen = Action.TRUCO
        else:
            # Prefer non-mazo actions so hands finish naturally and quickly.
            non_mazo = [a for a in legal if a != Action.IR_AL_MAZO]
            chosen = self._rng.choice(non_mazo or legal)

        is_retry_turn = self._turn_counter % 7 == 0
        is_fallback_turn = self._turn_counter % 11 == 0
        retries = 1 if is_retry_turn else 0
        parse_errors = 1 if is_retry_turn else 0
        provider_errors = 1 if is_fallback_turn else 0

        self.last_turn_trace = DummyTurnTrace(
            model=self.config.model,
            served_model=f"{self.config.model}-served",
            reasoning_effort=self.config.reasoning_effort,
            input_tokens=self._input_tokens,
            cached_tokens=self._cached_tokens,
            output_tokens=self._output_tokens,
            reasoning_tokens=120,
            latency_ms=42.5 + (self._turn_counter % 5) * 10.0,
            attempts=1 + retries,
            retries=retries,
            fallback_used=is_fallback_turn,
            fallback_reason="synthetic timeout" if is_fallback_turn else None,
            finish_reason="stop",
            parse_errors=parse_errors,
            provider_errors=provider_errors,
            parsed_reasoning=f"Selected {chosen.name} on trick {state.current_trick + 1}",
            reasoning_content_chars=310,
        )
        return chosen


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_pricing_table_and_cost_estimation() -> None:
    expected = {
        "qwen3.8-27b": ModelPricing(0.04, 0.01, 0.30),
        "qwen3.8-27b-bf16": ModelPricing(0.04, 0.01, 0.30),
        "deepseek-ai/DeepSeek-V4.1-Flash-1017": ModelPricing(0.076, 0.0015, 0.285),
        "zai-org/GLM-5.3-Flash": ModelPricing(0.08, 0.016, 0.27),
        "zai-org/GLM-5.3": ModelPricing(0.18, 0.162, 1.62),
    }
    for model, pricing in expected.items():
        assert PRICING_TABLE[model] == pricing

    # 1M input (400k cached, 600k uncached) + 500k output on qwen3.8-27b:
    # 0.6 * 0.04 + 0.4 * 0.01 + 0.5 * 0.30 = 0.024 + 0.004 + 0.15 = 0.178
    cost = estimate_cost_usd("qwen3.8-27b", 1_000_000, 400_000, 500_000)
    assert cost == pytest.approx(0.178)

    # Uncached clamps to 0 when cached_tokens > input_tokens.
    clamped = estimate_cost_usd("qwen3.8-27b", 100_000, 200_000, 0)
    assert clamped == pytest.approx(0.002)

    assert estimate_cost_usd("unknown-model", 1000, 0, 500) == 0.0
    assert estimate_cost_usd(None, 1000, 0, 500) == 0.0


@pytest.mark.parametrize("workers", [1, 3])
def test_triangular_tournament_full_visibility_and_mirrored_seats(
    tmp_path: Path, workers: int
) -> None:
    out_dir = tmp_path / f"tourney_w{workers}"
    contexts_log: list[MatchContext | None] = []
    created_instances: list[Agent] = []

    def factory(name: str, seed: int = 0, max_calls: int | None = None) -> Agent:
        if name == "heuristic":
            agent: Agent = HeuristicAgent()
        elif name == "random":
            agent = RandomAgent(seed=seed)
        elif name == "mock_llm":
            agent = DummyLLMAgent(
                name=name,
                model="zai-org/GLM-5.3-Flash",
                seed=seed,
                force_bluff=True,
                shared_contexts_log=contexts_log,
            )
        else:
            raise ValueError(f"Unexpected agent: {name}")
        created_instances.append(agent)
        return agent

    cfg = TournamentConfig(
        agents=["heuristic", "random", "mock_llm"],
        matches_per_pair=2,
        target_score=15,
        seed=123,
        output_dir=out_dir,
        workers=workers,
        reasoning_effort_override="high",
    )
    status = run_match_tournament(cfg, agent_factory=factory)

    # 3 unordered pairs * 2 matches_per_pair = 6 matches; 2 fresh instances per match = 12.
    assert status["state"] == "completed"
    assert status["total_scheduled_matches"] == 6
    assert status["completed_matches"] == 6
    assert status["in_progress_matches"] == 0
    assert len(created_instances) == 12
    assert len({id(a) for a in created_instances}) == 12

    turns = _read_jsonl(out_dir / "turns.jsonl")
    hands = _read_jsonl(out_dir / "hands.jsonl")
    matches = _read_jsonl(out_dir / "matches.jsonl")
    disk_status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))

    assert len(matches) == 6
    assert len(hands) == sum(m["hands_played"] for m in matches)
    assert len(turns) == sum(m["turns_played"] for m in matches)
    assert len(turns) == sum(h["turns_count"] for h in hands)
    assert disk_status["total_hands"] == len(hands)
    assert disk_status["total_turns"] == len(turns)
    assert REQUIRED_STATUS_FIELDS.issubset(disk_status.keys())

    # Validate mirrored seat balance and identical deal seeds within each pair's mirror group.
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for m in matches:
        assert REQUIRED_MATCH_FIELDS.issubset(m.keys())
        for agent_stat in m["agent_stats"].values():
            assert REQUIRED_MATCH_AGENT_STAT_FIELDS.issubset(agent_stat.keys())
        by_pair.setdefault(m["pair"], []).append(m)

    assert len(by_pair) == 3
    for pair_matches in by_pair.values():
        assert len(pair_matches) == 2
        slot0 = next(m for m in pair_matches if m["mirror_slot"] == 0)
        slot1 = next(m for m in pair_matches if m["mirror_slot"] == 1)
        assert slot0["seed"] == slot1["seed"]
        assert slot0["agent_p0"] == slot1["agent_p1"]
        assert slot0["agent_p1"] == slot1["agent_p0"]

    # Validate hand records and dealt-3-card envido consistency across all tricks.
    hand_envido_map: dict[tuple[str, int, int], int] = {}
    for h in hands:
        assert REQUIRED_HAND_FIELDS.issubset(h.keys())
        assert len(h["dealt_cards_p0"]) == 3
        assert len(h["dealt_cards_p1"]) == 3
        hand_envido_map[(h["match_id"], h["hand_number"], 0)] = h["envido_value_p0"]
        hand_envido_map[(h["match_id"], h["hand_number"], 1)] = h["envido_value_p1"]

    # Validate turn records, reasoning_effort override, and bluff detection.
    mock_turns = [t for t in turns if t["agent_name"] == "mock_llm"]
    assert mock_turns
    for t in turns:
        assert REQUIRED_TURN_FIELDS.issubset(t.keys())
        assert (
            t["envido_value"]
            == hand_envido_map[(t["match_id"], t["hand_number"], t["active_player"])]
        )
        if t["chosen_action"] in ("TRUCO", "RETRUCO", "VALE_CUATRO"):
            expected_bluff = max(t["hand_ranks"], default=0) < 10
            assert t["is_bluff_truco"] is expected_bluff
        else:
            assert t["is_bluff_truco"] is False

    for t in mock_turns:
        assert t["reasoning_effort"] == "high"
        assert t["served_model"] == "zai-org/GLM-5.3-Flash-served"
        assert t["input_tokens"] == 1200
        assert t["cached_tokens"] == 400
        assert t["output_tokens"] == 250
        assert t["reasoning_tokens"] == 120
        assert t["estimated_cost_usd"] > 0.0
        assert t["reasoning_content_chars"] == 310

    # Validate cost consistency across turns, matches, and status.json.
    turns_cost = sum(t["estimated_cost_usd"] for t in turns)
    matches_cost = sum(m["total_cost_usd"] for m in matches)
    assert disk_status["total_estimated_cost_usd"] == pytest.approx(turns_cost, rel=1e-4, abs=1e-6)
    assert disk_status["total_estimated_cost_usd"] == pytest.approx(matches_cost, rel=1e-4, abs=1e-6)

    # Validate standings invariants.
    standings = disk_status["standings"]
    assert set(standings.keys()) == {"heuristic", "random", "mock_llm"}
    assert sum(s["wins"] for s in standings.values()) == 6
    assert sum(s["losses"] for s in standings.values()) == 6
    assert sum(s["net_margin"] for s in standings.values()) == 0
    for s in standings.values():
        assert s["wins"] + s["losses"] == 4

    # Validate health metrics for mock_llm.
    health = disk_status["health"]["mock_llm"]
    assert health["calls"] >= len(mock_turns)
    assert health["mean_latency_ms"] > 0.0
    assert health["p95_latency_ms"] >= health["mean_latency_ms"]
    assert health["cost_usd"] == pytest.approx(turns_cost, rel=1e-4, abs=1e-6)
    assert len(health["recent_errors"]) <= 10

    # Validate MatchContext and HandSummary progression on hands 2+.
    assert contexts_log
    assert any(ctx is not None and ctx.hand_number == 1 and ctx.history == () for ctx in contexts_log)
    later_contexts = [ctx for ctx in contexts_log if ctx is not None and ctx.hand_number >= 2]
    assert later_contexts, "Expected multi-hand matches so hands 2+ receive HandSummary history"
    for ctx in later_contexts:
        assert ctx.target_score == 15
        assert len(ctx.history) == ctx.hand_number - 1
        assert [h.hand_number for h in ctx.history] == list(range(1, ctx.hand_number))
        last_summary = ctx.history[-1]
        assert last_summary.score_after_p0 <= 15 or last_summary.score_after_p1 <= 15
        assert last_summary.envido_summary
        assert last_summary.truco_summary


def test_resumability_skips_completed_matches_without_duplication(tmp_path: Path) -> None:
    out_dir = tmp_path / "resume_test"

    def factory(name: str, seed: int = 0) -> Agent:
        return HeuristicAgent() if name == "heuristic" else RandomAgent(seed=seed)

    # First run: 1 match per pair (3 matches total).
    cfg_part1 = TournamentConfig(
        agents=["heuristic", "random", "random_b"],
        matches_per_pair=1,
        target_score=15,
        seed=77,
        output_dir=out_dir,
        workers=1,
    )
    status1 = run_match_tournament(cfg_part1, agent_factory=factory)
    assert status1["state"] == "completed"
    assert status1["completed_matches"] == 3
    matches_after_1 = _read_jsonl(out_dir / "matches.jsonl")
    hands_after_1 = _read_jsonl(out_dir / "hands.jsonl")
    turns_after_1 = _read_jsonl(out_dir / "turns.jsonl")

    # Re-run exact same config: should skip all 3 and add zero duplicate lines.
    status_noop = run_match_tournament(cfg_part1, agent_factory=factory)
    assert status_noop["state"] == "completed"
    assert status_noop["completed_matches"] == 3
    assert len(_read_jsonl(out_dir / "matches.jsonl")) == len(matches_after_1)
    assert len(_read_jsonl(out_dir / "hands.jsonl")) == len(hands_after_1)
    assert len(_read_jsonl(out_dir / "turns.jsonl")) == len(turns_after_1)
    assert status_noop["standings"] == status1["standings"]

    # Expand to 2 matches per pair (6 total): should only play the 3 new matches.
    cfg_part2 = TournamentConfig(
        agents=["heuristic", "random", "random_b"],
        matches_per_pair=2,
        target_score=15,
        seed=77,
        output_dir=out_dir,
        workers=2,
    )
    status2 = run_match_tournament(cfg_part2, agent_factory=factory)
    assert status2["state"] == "completed"
    assert status2["completed_matches"] == 6

    matches_after_2 = _read_jsonl(out_dir / "matches.jsonl")
    assert len(matches_after_2) == 6
    assert len({m["match_id"] for m in matches_after_2}) == 6
    assert status2["total_hands"] == sum(m["hands_played"] for m in matches_after_2)
    assert status2["total_turns"] == sum(m["turns_played"] for m in matches_after_2)


def test_stop_file_halts_gracefully_before_start_and_mid_match(tmp_path: Path) -> None:
    # Case 1: STOP exists before start.
    out_pre = tmp_path / "stop_pre"
    out_pre.mkdir()
    (out_pre / "STOP").write_text("halt\n", encoding="utf-8")

    cfg_pre = TournamentConfig(
        agents=["heuristic", "random"],
        matches_per_pair=2,
        target_score=15,
        seed=11,
        output_dir=out_pre,
        workers=1,
    )
    status_pre = run_match_tournament(cfg_pre)
    assert status_pre["state"] == "stopped_by_user"
    assert status_pre["completed_matches"] == 0
    assert _read_jsonl(out_pre / "matches.jsonl") == []

    # Case 2: STOP appears during hand 1 of match 1 -> halts before hand 2 without writing partial match.
    out_mid = tmp_path / "stop_mid"
    stop_path = out_mid / "STOP"

    def factory(name: str, seed: int = 0) -> Agent:
        if name == "stopper":
            return DummyLLMAgent(
                name=name,
                seed=seed,
                stop_file_after_hand=(stop_path, 1),
            )
        return RandomAgent(seed=seed)

    cfg_mid = TournamentConfig(
        agents=["stopper", "random"],
        matches_per_pair=4,
        target_score=30,
        seed=99,
        output_dir=out_mid,
        workers=1,
    )
    status_mid = run_match_tournament(cfg_mid, agent_factory=factory)
    assert status_mid["state"] == "stopped_by_user"
    assert status_mid["in_progress_matches"] == 0
    assert status_mid["completed_matches"] < 4
    disk_status = json.loads((out_mid / "status.json").read_text(encoding="utf-8"))
    assert disk_status["state"] == "stopped_by_user"
    assert len(_read_jsonl(out_mid / "matches.jsonl")) == status_mid["completed_matches"]


def test_max_usd_budget_cap_halts_with_stopped_by_budget(tmp_path: Path) -> None:
    out_dir = tmp_path / "budget_cap"

    def factory(name: str, seed: int = 0) -> Agent:
        if name == "expensive_llm":
            # GLM-5.3 output is $1.62/Mtok -> 50k output tokens/turn = ~$0.081/turn (~$1+/match).
            return DummyLLMAgent(
                name=name,
                model="zai-org/GLM-5.3",
                seed=seed,
                input_tokens=10_000,
                cached_tokens=0,
                output_tokens=50_000,
            )
        return RandomAgent(seed=seed)

    cfg = TournamentConfig(
        agents=["expensive_llm", "random", "random_b"],
        matches_per_pair=2,
        target_score=15,
        seed=55,
        output_dir=out_dir,
        workers=1,
        max_usd=0.05,
    )
    status = run_match_tournament(cfg, agent_factory=factory)

    assert status["state"] == "stopped_by_budget"
    assert status["max_usd"] == pytest.approx(0.05)
    assert status["completed_matches"] == 1
    assert status["total_estimated_cost_usd"] >= 0.05

    disk_status = json.loads((out_dir / "status.json").read_text(encoding="utf-8"))
    assert disk_status["state"] == "stopped_by_budget"
    assert len(_read_jsonl(out_dir / "matches.jsonl")) == 1


def test_cli_runs_end_to_end_and_prints_progress(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--agents",
            "heuristic",
            "random",
            "--matches-per-pair",
            "2",
            "--target-score",
            "15",
            "--seed",
            "7",
            "--output-dir",
            str(out_dir),
            "--workers",
            "2",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "TOURNAMENT SUMMARY" in captured
    assert "state=completed" in captured
    assert (out_dir / "turns.jsonl").is_file()
    assert (out_dir / "hands.jsonl").is_file()
    assert (out_dir / "matches.jsonl").is_file()
    assert (out_dir / "status.json").is_file()
    assert len(_read_jsonl(out_dir / "matches.jsonl")) == 2


class _MockLegalProvider:
    """Minimal LLMProvider that parses the first listed legal action from the user prompt."""

    def complete(self, request: LLMRequest) -> LLMResponse:
        user_msg = request.messages[-1].content
        chosen = "IR_AL_MAZO"
        in_legal = False
        for line in user_msg.splitlines():
            if line.startswith("Legal actions"):
                in_legal = True
                continue
            if in_legal and line.startswith("- "):
                token = line[2:].split(" ", 1)[0].strip()
                if token != "IR_AL_MAZO":
                    chosen = token
                    break
        content = json.dumps({"action": chosen, "reasoning": f"Choosing {chosen}"})
        return LLMResponse(
            content=content,
            input_tokens=800,
            output_tokens=40,
            latency_ms=12.5,
        )


def test_real_llm_agent_works_without_last_turn_trace(tmp_path: Path) -> None:
    out_dir = tmp_path / "real_llm"

    def factory(name: str, seed: int = 0, max_calls: int | None = None) -> Agent:
        if name == "qwen_mock":
            return LLMAgent(
                config=LLMAgentConfig(
                    name="qwen_mock",
                    provider="openai_compat",
                    model="qwen3.8-27b",
                    max_calls=max_calls,
                ),
                provider=_MockLegalProvider(),
                seed=seed,
                sleep_fn=lambda _: None,
            )
        return RandomAgent(seed=seed)

    cfg = TournamentConfig(
        agents=["qwen_mock", "random"],
        matches_per_pair=2,
        target_score=15,
        seed=21,
        output_dir=out_dir,
        workers=2,
    )
    status = run_match_tournament(cfg, agent_factory=factory)
    assert status["state"] == "completed"
    assert status["completed_matches"] == 2

    qwen_turns = [t for t in _read_jsonl(out_dir / "turns.jsonl") if t["agent_name"] == "qwen_mock"]
    assert qwen_turns
    for t in qwen_turns:
        assert t["model"] == "qwen3.8-27b"
        assert t["input_tokens"] == 800
        assert t["output_tokens"] == 40
        assert t["attempts"] == 1
        assert t["fallback_used"] is False
        assert t["parsed_reasoning"] and t["parsed_reasoning"].startswith("Choosing ")
        assert t["estimated_cost_usd"] > 0.0


def test_tournament_config_validation(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="At least 2 agents"):
        TournamentConfig(agents=["only_one"], output_dir=tmp_path)
    with pytest.raises(ValueError, match="unique"):
        TournamentConfig(agents=["a", "a"], output_dir=tmp_path)
    with pytest.raises(ValueError, match="matches_per_pair"):
        TournamentConfig(agents=["a", "b"], matches_per_pair=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="target_score"):
        TournamentConfig(agents=["a", "b"], target_score=20, output_dir=tmp_path)
    with pytest.raises(ValueError, match="workers"):
        TournamentConfig(agents=["a", "b"], workers=0, output_dir=tmp_path)
    with pytest.raises(ValueError, match="max_usd"):
        TournamentConfig(agents=["a", "b"], max_usd=-1.0, output_dir=tmp_path)

