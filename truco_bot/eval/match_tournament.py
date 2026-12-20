"""Full-visibility multi-agent Truco match tournament harness with live JSONL tracing."""

from __future__ import annotations

import concurrent.futures
import dataclasses
import inspect
import itertools
import json
import math
import os
import random
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from truco_bot.agents.base import Agent
from truco_bot.agents.llm.config import HandSummary, MatchContext
from truco_bot.core.actions import Action
from truco_bot.core.rules import calculate_envido
from truco_bot.core.state import GameState, dealt_hand, get_legal_actions
from truco_bot.env.match_env import TrucoMatchEnv

_TRUCO_CALL_ACTIONS: frozenset[Action] = frozenset(
    {Action.TRUCO, Action.RETRUCO, Action.VALE_CUATRO}
)

_TRUCO_LEVEL_LABELS: dict[int, str] = {
    1: "Normal",
    2: "Truco",
    3: "Retruco",
    4: "Vale Cuatro",
}

_MAX_RECENT_ERRORS = 10


@dataclass(frozen=True, slots=True)
class ModelPricing:
    """Per-million-token pricing in USD for an LLM model."""

    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float


PRICING_TABLE: dict[str, ModelPricing] = {
    "qwen3.8-27b": ModelPricing(0.04, 0.01, 0.30),
    "qwen3.8-27b-bf16": ModelPricing(0.04, 0.01, 0.30),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": ModelPricing(0.076, 0.0015, 0.285),
    "zai-org/GLM-5.3-Flash": ModelPricing(0.08, 0.016, 0.27),
    "zai-org/GLM-5.3": ModelPricing(0.18, 0.162, 1.62),
    "beam-contributor": ModelPricing(0.0, 0.0, 0.0),
    "muse-ember-1.1-free": ModelPricing(0.0, 0.0, 0.0),
    "subq-savant-1.4-free": ModelPricing(0.0, 0.0, 0.0),
    "iceman-contributor-free": ModelPricing(0.0, 0.0, 0.0),
}


def estimate_cost_usd(
    model: str | None,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    pricing_table: Mapping[str, ModelPricing] | None = None,
) -> float:
    """Estimate USD cost for a turn given token counts and pricing table."""
    if not model:
        return 0.0
    table = PRICING_TABLE if pricing_table is None else pricing_table
    pricing = table.get(model)
    if pricing is None:
        return 0.0
    uncached = max(0, input_tokens - cached_tokens)
    cached = max(0, cached_tokens)
    output = max(0, output_tokens)
    return (
        uncached * pricing.input_usd_per_mtok
        + cached * pricing.cached_input_usd_per_mtok
        + output * pricing.output_usd_per_mtok
    ) / 1_000_000.0


@dataclass(slots=True)
class TournamentConfig:
    """Configuration for a round-robin full-match Truco tournament."""

    agents: list[str]
    output_dir: Path
    matches_per_pair: int = 20
    target_score: int = 15
    seed: int = 42
    workers: int = 1
    max_usd: float | None = None
    max_calls_per_match: int | None = None
    reasoning_effort_override: str | None = None

    def __post_init__(self) -> None:
        self.output_dir = Path(self.output_dir)
        if len(self.agents) < 2:
            raise ValueError(f"At least 2 agents required, got {len(self.agents)}")
        if len(set(self.agents)) != len(self.agents):
            raise ValueError(f"Agent names must be unique, got {self.agents!r}")
        if self.matches_per_pair < 1:
            raise ValueError(f"matches_per_pair must be >= 1, got {self.matches_per_pair}")
        if self.target_score not in (15, 30):
            raise ValueError(f"target_score must be 15 or 30, got {self.target_score}")
        if self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")
        if self.max_usd is not None and self.max_usd < 0:
            raise ValueError(f"max_usd must be >= 0 or None, got {self.max_usd}")


@dataclass(frozen=True, slots=True)
class ScheduledMatch:
    """Deterministic descriptor for a single scheduled tournament match."""

    match_id: str
    pair: str
    pair_index: int
    match_in_pair: int
    mirror_slot: int
    seed: int
    agent_p0: str
    agent_p1: str


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _accepts_match_context(fn: Any) -> bool:
    """Return True if ``fn`` accepts a ``match_context`` keyword argument."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "match_context" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            return True
    return False


def _get_trace_field(trace: Any, *names: str, default: Any = None) -> Any:
    if trace is None:
        return default
    if isinstance(trace, Mapping):
        for name in names:
            if name in trace:
                return trace[name]
        return default
    for name in names:
        if hasattr(trace, name):
            return getattr(trace, name)
    return default


def _count_errors(raw: Any) -> tuple[int, list[str]]:
    if raw is None:
        return 0, []
    if isinstance(raw, bool):
        return (1 if raw else 0), []
    if isinstance(raw, int):
        return max(0, raw), []
    if isinstance(raw, (list, tuple)):
        return len(raw), [str(item) for item in raw if item]
    return 1, [str(raw)]


def _build_schedule(config: TournamentConfig) -> list[ScheduledMatch]:
    """Build interleaved, mirrored schedule across all unordered pairs of agents."""
    pairs = list(itertools.combinations(config.agents, 2))
    schedule: list[ScheduledMatch] = []
    for k in range(config.matches_per_pair):
        mirror_group = k // 2
        mirror_slot = k % 2
        for pair_index, (agent_a, agent_b) in enumerate(pairs):
            seed_rng = random.Random(f"{config.seed}|{agent_a}|{agent_b}|{mirror_group}")
            deal_seed = seed_rng.randint(0, 2**31 - 1)
            agent_p0, agent_p1 = (agent_a, agent_b) if mirror_slot == 0 else (agent_b, agent_a)
            schedule.append(
                ScheduledMatch(
                    match_id=f"p{pair_index:02d}_m{k:04d}",
                    pair=f"{agent_a} vs {agent_b}",
                    pair_index=pair_index,
                    match_in_pair=k,
                    mirror_slot=mirror_slot,
                    seed=deal_seed,
                    agent_p0=agent_p0,
                    agent_p1=agent_p1,
                )
            )
    return schedule


def _instantiate_agent(
    agent_factory: Callable[..., Agent],
    name: str,
    *,
    seed: int,
    max_calls: int | None,
    reasoning_effort_override: str | None,
) -> Agent:
    """Create a fresh agent instance and apply config overrides defensively."""
    agent: Agent | None = None
    call_variants: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    if max_calls is not None:
        call_variants.append(((name,), {"seed": seed, "max_calls": max_calls}))
    call_variants.extend(
        [
            ((name,), {"seed": seed}),
            ((name,), {}),
        ]
    )

    last_type_error: TypeError | None = None
    for args, kwargs in call_variants:
        try:
            agent = agent_factory(*args, **kwargs)
            break
        except TypeError as exc:
            last_type_error = exc
    if agent is None:
        raise last_type_error or TypeError(f"Failed to invoke agent_factory for {name!r}")

    cfg = getattr(agent, "config", None)
    if dataclasses.is_dataclass(cfg):
        replacements: dict[str, Any] = {}
        if (
            max_calls is not None
            and hasattr(cfg, "max_calls")
            and cfg.max_calls != max_calls
        ):
            replacements["max_calls"] = max_calls
        if reasoning_effort_override is not None and hasattr(cfg, "reasoning_effort"):
            replacements["reasoning_effort"] = reasoning_effort_override
        if replacements:
            agent.config = dataclasses.replace(cfg, **replacements)

    return agent


def _empty_match_agent_stats() -> dict[str, Any]:
    return {
        "calls": 0,
        "decisions": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "retries": 0,
        "fallbacks": 0,
        "parse_errors": 0,
        "provider_errors": 0,
        "total_latency_ms": 0.0,
        "estimated_cost_usd": 0.0,
    }


def _finalize_match_agent_stats(raw: dict[str, Any]) -> dict[str, Any]:
    calls = int(raw["calls"])
    decisions = int(raw["decisions"])
    denom = decisions if decisions > 0 else calls
    mean_latency_ms = float(raw["total_latency_ms"]) / denom if denom > 0 else 0.0
    return {
        "calls": calls,
        "input_tokens": int(raw["input_tokens"]),
        "cached_tokens": int(raw["cached_tokens"]),
        "output_tokens": int(raw["output_tokens"]),
        "reasoning_tokens": int(raw["reasoning_tokens"]),
        "retries": int(raw["retries"]),
        "fallbacks": int(raw["fallbacks"]),
        "parse_errors": int(raw["parse_errors"]),
        "provider_errors": int(raw["provider_errors"]),
        "mean_latency_ms": round(mean_latency_ms, 3),
        "estimated_cost_usd": round(float(raw["estimated_cost_usd"]), 8),
    }


def _build_hand_summary(
    *,
    hand_number: int,
    mano: int,
    hand: GameState,
    envido_pts_p0: int,
    envido_pts_p1: int,
    truco_declined: bool,
    mazo_player: int | None,
    total_pts_p0: int,
    total_pts_p1: int,
    score_after_p0: int,
    score_after_p1: int,
    match_winner: int | None,
) -> HandSummary:
    if hand.envido_chain:
        chain_str = " -> ".join(a.name for a in hand.envido_chain)
        if envido_pts_p0 > 0:
            envido_summary = f"{chain_str} (P0 won +{envido_pts_p0})"
        elif envido_pts_p1 > 0:
            envido_summary = f"{chain_str} (P1 won +{envido_pts_p1})"
        else:
            envido_summary = chain_str
    else:
        envido_summary = "Not called"

    level_label = _TRUCO_LEVEL_LABELS.get(hand.truco_level, f"Level {hand.truco_level}")
    if hand.winner is None:
        truco_summary = "Ended by Envido"
    elif truco_declined:
        truco_summary = f"{level_label} declined (P{hand.winner} won +{hand.points_won})"
    elif mazo_player is not None:
        truco_summary = f"{level_label}, folded (P{hand.winner} won +{hand.points_won})"
    else:
        truco_summary = f"{level_label} (P{hand.winner} won +{hand.points_won})"

    if hand.winner is not None:
        winner = hand.winner
    elif match_winner is not None:
        winner = match_winner
    else:
        winner = 0 if total_pts_p0 >= total_pts_p1 else 1

    return HandSummary(
        hand_number=hand_number,
        mano=mano,
        envido_summary=envido_summary,
        truco_summary=truco_summary,
        winner=winner,
        points_delta_p0=total_pts_p0,
        points_delta_p1=total_pts_p1,
        score_after_p0=score_after_p0,
        score_after_p1=score_after_p1,
    )


class _TournamentRecorder:
    """Thread-safe JSONL trace writer and atomic status.json state manager."""

    def __init__(
        self,
        config: TournamentConfig,
        total_scheduled_matches: int,
        pricing_table: Mapping[str, ModelPricing] | None = None,
    ) -> None:
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pricing_table = PRICING_TABLE if pricing_table is None else pricing_table

        self.turns_path = self.output_dir / "turns.jsonl"
        self.hands_path = self.output_dir / "hands.jsonl"
        self.matches_path = self.output_dir / "matches.jsonl"
        self.status_path = self.output_dir / "status.json"
        self.stop_file = self.output_dir / "STOP"

        self._lock = threading.Lock()
        self._turns_fp = self.turns_path.open("a", encoding="utf-8")
        self._hands_fp = self.hands_path.open("a", encoding="utf-8")
        self._matches_fp = self.matches_path.open("a", encoding="utf-8")

        self.started_at_utc = _utc_now_iso()
        self.state = "running"
        self.total_scheduled_matches = total_scheduled_matches
        self.completed_matches = 0
        self.in_progress_matches = 0
        self.total_hands = 0
        self.total_turns = 0
        self.total_estimated_cost_usd = 0.0

        self._standings: dict[str, dict[str, int]] = {
            name: {"wins": 0, "losses": 0, "net_margin": 0, "total_score": 0}
            for name in config.agents
        }
        self._health: dict[str, dict[str, Any]] = {
            name: {
                "calls": 0,
                "decisions": 0,
                "fallbacks": 0,
                "retries": 0,
                "parse_errors": 0,
                "provider_errors": 0,
                "total_latency_ms": 0.0,
                "latencies_ms": [],
                "cost_usd": 0.0,
                "recent_errors": deque(maxlen=_MAX_RECENT_ERRORS),
            }
            for name in config.agents
        }

    def close(self) -> None:
        with self._lock:
            for fp in (self._turns_fp, self._hands_fp, self._matches_fp):
                try:
                    fp.flush()
                    fp.close()
                except OSError:
                    pass

    def _ensure_agent_buckets(self, agent_name: str) -> None:
        if agent_name not in self._standings:
            self._standings[agent_name] = {
                "wins": 0,
                "losses": 0,
                "net_margin": 0,
                "total_score": 0,
            }
        if agent_name not in self._health:
            self._health[agent_name] = {
                "calls": 0,
                "decisions": 0,
                "fallbacks": 0,
                "retries": 0,
                "parse_errors": 0,
                "provider_errors": 0,
                "total_latency_ms": 0.0,
                "latencies_ms": [],
                "cost_usd": 0.0,
                "recent_errors": deque(maxlen=_MAX_RECENT_ERRORS),
            }

    def load_existing_progress(self) -> set[str]:
        """Restore completed matches from existing matches.jsonl and turns.jsonl."""
        completed_ids: set[str] = set()
        if not self.matches_path.is_file():
            return completed_ids

        match_records: list[dict[str, Any]] = []
        with self.matches_path.open("r", encoding="utf-8") as fp:
            for line in fp:
                stripped = line.strip()
                if not stripped:
                    continue
                record = json.loads(stripped)
                match_id = str(record["match_id"])
                if match_id in completed_ids:
                    continue
                completed_ids.add(match_id)
                match_records.append(record)

        latencies_by_agent: dict[str, list[float]] = {}
        decisions_by_agent: dict[str, int] = {}
        if completed_ids and self.turns_path.is_file():
            with self.turns_path.open("r", encoding="utf-8") as fp:
                for line in fp:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    turn = json.loads(stripped)
                    if str(turn.get("match_id", "")) not in completed_ids:
                        continue
                    agent_name = str(turn.get("agent_name", ""))
                    if not agent_name:
                        continue
                    lat = float(turn.get("latency_ms", 0.0))
                    latencies_by_agent.setdefault(agent_name, []).append(lat)
                    decisions_by_agent[agent_name] = decisions_by_agent.get(agent_name, 0) + 1

        with self._lock:
            for rec in match_records:
                self.completed_matches += 1
                self.total_hands += int(rec.get("hands_played", 0))
                self.total_turns += int(rec.get("turns_played", 0))
                self.total_estimated_cost_usd += float(rec.get("total_cost_usd", 0.0))

                p0 = str(rec["agent_p0"])
                p1 = str(rec["agent_p1"])
                s0 = int(rec["score_p0"])
                s1 = int(rec["score_p1"])
                winner = str(rec["winner"])
                self._ensure_agent_buckets(p0)
                self._ensure_agent_buckets(p1)

                self._standings[p0]["total_score"] += s0
                self._standings[p1]["total_score"] += s1
                self._standings[p0]["net_margin"] += s0 - s1
                self._standings[p1]["net_margin"] += s1 - s0
                if winner == p0:
                    self._standings[p0]["wins"] += 1
                    self._standings[p1]["losses"] += 1
                else:
                    self._standings[p1]["wins"] += 1
                    self._standings[p0]["losses"] += 1

                agent_stats = rec.get("agent_stats", {})
                if isinstance(agent_stats, Mapping):
                    for agent_name, stats in agent_stats.items():
                        self._ensure_agent_buckets(agent_name)
                        h = self._health[agent_name]
                        calls = int(stats.get("calls", 0))
                        h["calls"] += calls
                        h["fallbacks"] += int(stats.get("fallbacks", 0))
                        h["retries"] += int(stats.get("retries", 0))
                        h["parse_errors"] += int(stats.get("parse_errors", 0))
                        h["provider_errors"] += int(stats.get("provider_errors", 0))
                        h["cost_usd"] += float(stats.get("estimated_cost_usd", 0.0))
                        h["total_latency_ms"] += float(stats.get("mean_latency_ms", 0.0)) * calls

            for agent_name, lats in latencies_by_agent.items():
                self._ensure_agent_buckets(agent_name)
                h = self._health[agent_name]
                h["latencies_ms"].extend(lats)
                h["decisions"] = decisions_by_agent.get(agent_name, h["calls"])
                h["total_latency_ms"] = sum(lats)

        return completed_ids

    def should_stop_for_user(self) -> bool:
        return self.stop_file.exists()

    def budget_exceeded(self) -> bool:
        if self.config.max_usd is None:
            return False
        with self._lock:
            return self.total_estimated_cost_usd >= self.config.max_usd

    def mark_match_started(self) -> None:
        with self._lock:
            self.in_progress_matches += 1
            self._write_status_locked()

    def mark_match_aborted(self) -> None:
        with self._lock:
            self.in_progress_matches = max(0, self.in_progress_matches - 1)
            self._write_status_locked()

    def record_turn(self, turn_record: dict[str, Any], error_messages: list[str]) -> None:
        with self._lock:
            self._turns_fp.write(json.dumps(turn_record, ensure_ascii=False) + "\n")
            self._turns_fp.flush()

            agent_name = str(turn_record["agent_name"])
            self._ensure_agent_buckets(agent_name)
            h = self._health[agent_name]
            h["calls"] += int(turn_record["attempts"])
            h["decisions"] += 1
            if turn_record["fallback_used"]:
                h["fallbacks"] += 1
            h["retries"] += int(turn_record["retries"])
            h["parse_errors"] += int(turn_record["parse_errors"])
            h["provider_errors"] += int(turn_record["provider_errors"])
            latency_ms = float(turn_record["latency_ms"])
            h["total_latency_ms"] += latency_ms
            h["latencies_ms"].append(latency_ms)
            cost_usd = float(turn_record["estimated_cost_usd"])
            h["cost_usd"] += cost_usd
            for msg in error_messages:
                h["recent_errors"].append(msg)

            self.total_turns += 1
            self.total_estimated_cost_usd += cost_usd

    def record_hand(self, hand_record: dict[str, Any]) -> None:
        with self._lock:
            self._hands_fp.write(json.dumps(hand_record, ensure_ascii=False) + "\n")
            self._hands_fp.flush()
            self.total_hands += 1
            self._write_status_locked()

    def record_match(self, match_record: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._matches_fp.write(json.dumps(match_record, ensure_ascii=False) + "\n")
            self._matches_fp.flush()

            self.completed_matches += 1
            self.in_progress_matches = max(0, self.in_progress_matches - 1)

            p0 = str(match_record["agent_p0"])
            p1 = str(match_record["agent_p1"])
            s0 = int(match_record["score_p0"])
            s1 = int(match_record["score_p1"])
            winner = str(match_record["winner"])

            self._ensure_agent_buckets(p0)
            self._ensure_agent_buckets(p1)
            self._standings[p0]["total_score"] += s0
            self._standings[p1]["total_score"] += s1
            self._standings[p0]["net_margin"] += s0 - s1
            self._standings[p1]["net_margin"] += s1 - s0
            if winner == p0:
                self._standings[p0]["wins"] += 1
                self._standings[p1]["losses"] += 1
            else:
                self._standings[p1]["wins"] += 1
                self._standings[p0]["losses"] += 1

            return self._write_status_locked()

    def set_state(self, state: str, error_message: str | None = None) -> dict[str, Any]:
        with self._lock:
            self.state = state
            if error_message is not None:
                for agent_name in self._health:
                    self._health[agent_name]["recent_errors"].append(error_message)
                    break
            return self._write_status_locked()

    def status_snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._build_status_locked()

    def _build_status_locked(self) -> dict[str, Any]:
        standings_out: dict[str, dict[str, Any]] = {}
        for name, st in self._standings.items():
            played = st["wins"] + st["losses"]
            standings_out[name] = {
                "wins": st["wins"],
                "losses": st["losses"],
                "matches_played": played,
                "win_rate": round((st["wins"] / played) * 100.0, 2) if played > 0 else 0.0,
                "net_margin": st["net_margin"],
                "avg_score": round(st["total_score"] / played, 3) if played > 0 else 0.0,
            }

        health_out: dict[str, dict[str, Any]] = {}
        for name, h in self._health.items():
            calls = int(h["calls"])
            decisions = int(h["decisions"])
            fallbacks = int(h["fallbacks"])
            denom_fb = max(decisions, fallbacks) if decisions > 0 else max(calls, fallbacks)
            fallback_rate = fallbacks / denom_fb if denom_fb > 0 else 0.0
            lats: list[float] = h["latencies_ms"]
            if lats:
                mean_lat = sum(lats) / len(lats)
                p95_lat = _percentile(lats, 0.95)
            else:
                mean_lat = h["total_latency_ms"] / calls if calls > 0 else 0.0
                p95_lat = 0.0

            health_out[name] = {
                "calls": calls,
                "fallbacks": fallbacks,
                "fallback_rate": round(fallback_rate, 6),
                "retries": int(h["retries"]),
                "parse_errors": int(h["parse_errors"]),
                "provider_errors": int(h["provider_errors"]),
                "mean_latency_ms": round(mean_lat, 3),
                "p95_latency_ms": round(p95_lat, 3),
                "cost_usd": round(float(h["cost_usd"]), 8),
                "recent_errors": list(h["recent_errors"]),
            }

        return {
            "state": self.state,
            "started_at_utc": self.started_at_utc,
            "updated_at_utc": _utc_now_iso(),
            "total_scheduled_matches": self.total_scheduled_matches,
            "completed_matches": self.completed_matches,
            "in_progress_matches": self.in_progress_matches,
            "total_hands": self.total_hands,
            "total_turns": self.total_turns,
            "total_estimated_cost_usd": round(self.total_estimated_cost_usd, 8),
            "max_usd": self.config.max_usd,
            "standings": standings_out,
            "health": health_out,
        }

    def _write_status_locked(self) -> dict[str, Any]:
        payload = self._build_status_locked()
        tmp_path = self.output_dir / ".status.json.tmp"
        with tmp_path.open("w", encoding="utf-8") as fp:
            json.dump(payload, fp, indent=2, ensure_ascii=False)
            fp.write("\n")
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_path, self.status_path)
        return payload


def _extract_turn_telemetry(
    agent: Agent,
    *,
    prev_telemetry_snap: Any,
    prev_reasoning_len: int,
    wall_latency_ms: float,
    pricing_table: Mapping[str, ModelPricing],
) -> tuple[dict[str, Any], list[str]]:
    """Defensively extract per-turn LLM metadata from last_turn_trace or telemetry deltas."""
    cfg = getattr(agent, "config", None)
    cfg_model = getattr(cfg, "model", None)
    cfg_reasoning_effort = getattr(cfg, "reasoning_effort", None)

    trace = getattr(agent, "last_turn_trace", None)
    error_messages: list[str] = []

    if trace is not None:
        model = _get_trace_field(trace, "model", default=cfg_model)
        served_model = _get_trace_field(trace, "served_model", default=None)
        reasoning_effort = _get_trace_field(trace, "reasoning_effort", default=cfg_reasoning_effort)
        input_tokens = int(_get_trace_field(trace, "input_tokens", default=0) or 0)
        cached_tokens = int(
            _get_trace_field(trace, "cached_tokens", "cached_input_tokens", default=0) or 0
        )
        output_tokens = int(_get_trace_field(trace, "output_tokens", default=0) or 0)
        reasoning_tokens = int(_get_trace_field(trace, "reasoning_tokens", default=0) or 0)
        raw_latency = _get_trace_field(trace, "latency_ms", default=None)
        latency_ms = float(raw_latency) if raw_latency is not None else wall_latency_ms
        retries = int(_get_trace_field(trace, "retries", "retry_count", default=0) or 0)
        raw_attempts = _get_trace_field(trace, "attempts", default=None)
        attempts = int(raw_attempts) if raw_attempts is not None else (1 + retries)
        fallback_used = bool(
            _get_trace_field(trace, "fallback_used", "used_fallback", default=False)
        )
        fallback_reason = _get_trace_field(trace, "fallback_reason", default=None)
        finish_reason = _get_trace_field(trace, "finish_reason", default=None)
        parse_errors, parse_msgs = _count_errors(_get_trace_field(trace, "parse_errors", default=0))
        provider_errors, provider_msgs = _count_errors(
            _get_trace_field(trace, "provider_errors", default=0)
        )
        error_messages.extend(parse_msgs)
        error_messages.extend(provider_msgs)
        if fallback_used and fallback_reason:
            error_messages.append(str(fallback_reason))

        parsed_reasoning = _get_trace_field(trace, "parsed_reasoning", "reasoning", default=None)
        raw_rc_chars = _get_trace_field(trace, "reasoning_content_chars", default=None)
        if raw_rc_chars is not None:
            reasoning_content_chars = int(raw_rc_chars)
        else:
            raw_rc = _get_trace_field(trace, "reasoning_content", default=None)
            reasoning_content_chars = len(raw_rc) if isinstance(raw_rc, str) else 0
    else:
        model = cfg_model
        served_model = None
        reasoning_effort = cfg_reasoning_effort
        input_tokens = 0
        cached_tokens = 0
        output_tokens = 0
        reasoning_tokens = 0
        latency_ms = wall_latency_ms
        attempts = 1
        retries = 0
        fallback_used = False
        fallback_reason = None
        finish_reason = None
        parse_errors = 0
        provider_errors = 0
        parsed_reasoning = None
        reasoning_content_chars = 0

        telemetry = getattr(agent, "telemetry", None)
        snap_fn = getattr(telemetry, "snapshot", None)
        if prev_telemetry_snap is not None and callable(snap_fn):
            curr = snap_fn()
            attempts = max(0, int(curr.calls) - int(prev_telemetry_snap.calls))
            input_tokens = max(0, int(curr.input_tokens) - int(prev_telemetry_snap.input_tokens))
            output_tokens = max(0, int(curr.output_tokens) - int(prev_telemetry_snap.output_tokens))
            retries = max(0, int(curr.retry_count) - int(prev_telemetry_snap.retry_count))
            fallback_used = int(curr.fallback_count) > int(prev_telemetry_snap.fallback_count)
            delta_lat = float(curr.total_latency_ms) - float(prev_telemetry_snap.total_latency_ms)
            if delta_lat > 0:
                latency_ms = delta_lat

    if parsed_reasoning is None:
        hand_reasoning = getattr(agent, "hand_reasoning", None)
        if hand_reasoning is not None and len(hand_reasoning) > prev_reasoning_len:
            last_entry = hand_reasoning[-1]
            parsed_reasoning = getattr(last_entry, "reasoning", None)
            if fallback_used and fallback_reason is None and isinstance(parsed_reasoning, str):
                fallback_reason = parsed_reasoning
                error_messages.append(fallback_reason)

    pricing_model = model if (model and model in pricing_table) else served_model
    cost_usd = estimate_cost_usd(
        pricing_model,
        input_tokens,
        cached_tokens,
        output_tokens,
        pricing_table=pricing_table,
    )

    return (
        {
            "model": model,
            "served_model": served_model,
            "reasoning_effort": reasoning_effort,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "latency_ms": round(latency_ms, 3),
            "attempts": attempts,
            "retries": retries,
            "fallback_used": fallback_used,
            "fallback_reason": fallback_reason,
            "finish_reason": finish_reason,
            "parse_errors": parse_errors,
            "provider_errors": provider_errors,
            "parsed_reasoning": parsed_reasoning,
            "reasoning_content_chars": reasoning_content_chars,
            "estimated_cost_usd": round(cost_usd, 8),
        },
        error_messages,
    )


def _play_scheduled_match(
    scheduled: ScheduledMatch,
    config: TournamentConfig,
    recorder: _TournamentRecorder,
    agent_factory: Callable[..., Agent],
) -> dict[str, Any] | None:
    """Execute one full match with live turn/hand tracing. Returns None if aborted by STOP."""
    if recorder.should_stop_for_user():
        return None

    recorder.mark_match_started()
    match_started = time.perf_counter()

    seed_p0 = (scheduled.seed * 2) & 0x7FFFFFFF
    seed_p1 = (scheduled.seed * 2 + 1) & 0x7FFFFFFF
    p0_agent = _instantiate_agent(
        agent_factory,
        scheduled.agent_p0,
        seed=seed_p0,
        max_calls=config.max_calls_per_match,
        reasoning_effort_override=config.reasoning_effort_override,
    )
    p1_agent = _instantiate_agent(
        agent_factory,
        scheduled.agent_p1,
        seed=seed_p1,
        max_calls=config.max_calls_per_match,
        reasoning_effort_override=config.reasoning_effort_override,
    )

    env = TrucoMatchEnv(target_score=config.target_score, seed=scheduled.seed)
    env.reset(seed=scheduled.seed)

    hand_history: list[HandSummary] = []
    match_agent_stats: dict[str, dict[str, Any]] = {
        scheduled.agent_p0: _empty_match_agent_stats(),
        scheduled.agent_p1: _empty_match_agent_stats(),
    }
    hands_played = 0
    turns_played = 0

    while not env.is_match_done:
        if recorder.should_stop_for_user():
            recorder.mark_match_aborted()
            return None

        p0_agent.reset()
        p1_agent.reset()

        hand_started = time.perf_counter()
        hand_number = env.match.state.hand_index + 1
        hand_state = env.hand_state
        mano = hand_state.mano
        hand_start_score_p0 = env.match_score_p0
        hand_start_score_p1 = env.match_score_p1
        dealt_cards_p0 = [str(c) for c in hand_state.hands[0]]
        dealt_cards_p1 = [str(c) for c in hand_state.hands[1]]
        envido_value_p0 = calculate_envido(hand_state.hands[0])
        envido_value_p1 = calculate_envido(hand_state.hands[1])

        envido_pts_p0 = 0
        envido_pts_p1 = 0
        truco_declined = False
        mazo_player: int | None = None
        turn_in_hand = 0

        while not env.is_hand_done and not env.is_match_done:
            state = env.hand_state
            active = state.active_player
            agent = p0_agent if active == 0 else p1_agent
            agent_name = scheduled.agent_p0 if active == 0 else scheduled.agent_p1
            opponent_name = scheduled.agent_p1 if active == 0 else scheduled.agent_p0

            turn_in_hand += 1
            turns_played += 1

            # Capture pre-action state snapshot before stepping the environment.
            trick_num = state.current_trick + 1
            match_score_self = env.match_score_p0 if active == 0 else env.match_score_p1
            match_score_opp = env.match_score_p1 if active == 0 else env.match_score_p0
            is_mano = state.mano == active
            hand_cards = [str(c) for c in state.hands[active]]
            hand_ranks = [c.truco_rank for c in state.hands[active]]
            active_envido = calculate_envido(dealt_hand(state, active))
            truco_level = state.truco_level
            pending_envido = state.pending_envido_response
            pending_truco = state.pending_truco_response
            envido_chain = [a.name for a in state.envido_chain]
            legal_actions = [a.name for a in get_legal_actions(state)]

            ctx = MatchContext(
                target_score=config.target_score,
                match_score_p0=env.match_score_p0,
                match_score_p1=env.match_score_p1,
                hand_number=hand_number,
                history=tuple(hand_history),
            )

            telemetry = getattr(agent, "telemetry", None)
            snap_fn = getattr(telemetry, "snapshot", None)
            prev_snap = snap_fn() if callable(snap_fn) else None
            prev_reasoning_len = len(getattr(agent, "hand_reasoning", ()))

            turn_t0 = time.perf_counter()
            if hasattr(agent, "act_from_state"):
                act_fn = agent.act_from_state
                if _accepts_match_context(act_fn):
                    action = act_fn(state, match_context=ctx)
                else:
                    action = act_fn(state)
            else:
                action = agent.act(env.get_obs(active), env.get_action_mask())
            wall_latency_ms = (time.perf_counter() - turn_t0) * 1000.0

            is_bluff_truco = action in _TRUCO_CALL_ACTIONS and max(hand_ranks, default=0) < 10

            meta, error_messages = _extract_turn_telemetry(
                agent,
                prev_telemetry_snap=prev_snap,
                prev_reasoning_len=prev_reasoning_len,
                wall_latency_ms=wall_latency_ms,
                pricing_table=recorder.pricing_table,
            )

            turn_record: dict[str, Any] = {
                "match_id": scheduled.match_id,
                "pair": scheduled.pair,
                "match_seed": scheduled.seed,
                "hand_number": hand_number,
                "turn_in_hand": turn_in_hand,
                "trick": trick_num,
                "active_player": active,
                "agent_name": agent_name,
                "opponent_name": opponent_name,
                "model": meta["model"],
                "served_model": meta["served_model"],
                "reasoning_effort": meta["reasoning_effort"],
                "match_score_self": match_score_self,
                "match_score_opp": match_score_opp,
                "is_mano": is_mano,
                "hand_cards": hand_cards,
                "hand_ranks": hand_ranks,
                "envido_value": active_envido,
                "truco_level": truco_level,
                "pending_envido": pending_envido,
                "pending_truco": pending_truco,
                "envido_chain": envido_chain,
                "legal_actions": legal_actions,
                "chosen_action": action.name,
                "is_bluff_truco": is_bluff_truco,
                "input_tokens": meta["input_tokens"],
                "cached_tokens": meta["cached_tokens"],
                "output_tokens": meta["output_tokens"],
                "reasoning_tokens": meta["reasoning_tokens"],
                "latency_ms": meta["latency_ms"],
                "attempts": meta["attempts"],
                "retries": meta["retries"],
                "fallback_used": meta["fallback_used"],
                "fallback_reason": meta["fallback_reason"],
                "finish_reason": meta["finish_reason"],
                "parse_errors": meta["parse_errors"],
                "provider_errors": meta["provider_errors"],
                "parsed_reasoning": meta["parsed_reasoning"],
                "reasoning_content_chars": meta["reasoning_content_chars"],
                "estimated_cost_usd": meta["estimated_cost_usd"],
                "timestamp_utc": _utc_now_iso(),
            }
            recorder.record_turn(turn_record, error_messages)

            agg = match_agent_stats[agent_name]
            agg["calls"] += meta["attempts"]
            agg["decisions"] += 1
            agg["input_tokens"] += meta["input_tokens"]
            agg["cached_tokens"] += meta["cached_tokens"]
            agg["output_tokens"] += meta["output_tokens"]
            agg["reasoning_tokens"] += meta["reasoning_tokens"]
            agg["retries"] += meta["retries"]
            if meta["fallback_used"]:
                agg["fallbacks"] += 1
            agg["parse_errors"] += meta["parse_errors"]
            agg["provider_errors"] += meta["provider_errors"]
            agg["total_latency_ms"] += meta["latency_ms"]
            agg["estimated_cost_usd"] += meta["estimated_cost_usd"]

            score_p0_before = env.match_score_p0
            score_p1_before = env.match_score_p1
            env.step(action)

            if action in (Action.QUIERO_ENVIDO, Action.NO_QUIERO_ENVIDO):
                envido_pts_p0 += env.match_score_p0 - score_p0_before
                envido_pts_p1 += env.match_score_p1 - score_p1_before
            elif action == Action.NO_QUIERO_TRUCO:
                truco_declined = True
            elif action == Action.IR_AL_MAZO:
                mazo_player = active

        hands_played += 1
        final_hand = env.hand_state
        total_pts_p0 = env.match_score_p0 - hand_start_score_p0
        total_pts_p1 = env.match_score_p1 - hand_start_score_p1

        envido_called = len(final_hand.envido_chain) > 0
        if Action.QUIERO_ENVIDO in final_hand.envido_chain:
            envido_accepted: bool | None = True
        elif Action.NO_QUIERO_ENVIDO in final_hand.envido_chain:
            envido_accepted = False
        else:
            envido_accepted = None

        truco_caller_agent = (
            scheduled.agent_p0
            if final_hand.truco_caller == 0
            else (scheduled.agent_p1 if final_hand.truco_caller == 1 else None)
        )
        mazo_agent = (
            scheduled.agent_p0
            if mazo_player == 0
            else (scheduled.agent_p1 if mazo_player == 1 else None)
        )
        hand_winner_agent = (
            scheduled.agent_p0
            if final_hand.winner == 0
            else (scheduled.agent_p1 if final_hand.winner == 1 else None)
        )
        truco_pts_won = final_hand.points_won if final_hand.winner is not None else 0

        hand_record: dict[str, Any] = {
            "match_id": scheduled.match_id,
            "pair": scheduled.pair,
            "hand_number": hand_number,
            "mano_agent": scheduled.agent_p0 if mano == 0 else scheduled.agent_p1,
            "agent_p0": scheduled.agent_p0,
            "agent_p1": scheduled.agent_p1,
            "dealt_cards_p0": dealt_cards_p0,
            "dealt_cards_p1": dealt_cards_p1,
            "envido_value_p0": envido_value_p0,
            "envido_value_p1": envido_value_p1,
            "envido_called": envido_called,
            "envido_chain": [a.name for a in final_hand.envido_chain],
            "envido_accepted": envido_accepted,
            "envido_pts_p0": envido_pts_p0,
            "envido_pts_p1": envido_pts_p1,
            "truco_level": final_hand.truco_level,
            "truco_caller_agent": truco_caller_agent,
            "truco_declined": truco_declined,
            "mazo_agent": mazo_agent,
            "hand_winner_agent": hand_winner_agent,
            "truco_pts_won": truco_pts_won,
            "total_pts_p0": total_pts_p0,
            "total_pts_p1": total_pts_p1,
            "score_after_p0": env.match_score_p0,
            "score_after_p1": env.match_score_p1,
            "tricks_played": len(final_hand.trick_results),
            "turns_count": turn_in_hand,
            "duration_s": round(time.perf_counter() - hand_started, 6),
            "timestamp_utc": _utc_now_iso(),
        }
        recorder.record_hand(hand_record)

        hand_history.append(
            _build_hand_summary(
                hand_number=hand_number,
                mano=mano,
                hand=final_hand,
                envido_pts_p0=envido_pts_p0,
                envido_pts_p1=envido_pts_p1,
                truco_declined=truco_declined,
                mazo_player=mazo_player,
                total_pts_p0=total_pts_p0,
                total_pts_p1=total_pts_p1,
                score_after_p0=env.match_score_p0,
                score_after_p1=env.match_score_p1,
                match_winner=env.match_winner,
            )
        )

        if not env.is_match_done:
            env.next_hand()

    winner_idx = env.match_winner if env.match_winner is not None else (
        0 if env.match_score_p0 >= env.match_score_p1 else 1
    )
    winner_name = scheduled.agent_p0 if winner_idx == 0 else scheduled.agent_p1
    finalized_stats = {
        name: _finalize_match_agent_stats(raw) for name, raw in match_agent_stats.items()
    }
    total_cost_usd = sum(float(s["estimated_cost_usd"]) for s in finalized_stats.values())

    return {
        "match_id": scheduled.match_id,
        "pair": scheduled.pair,
        "pair_index": scheduled.pair_index,
        "mirror_slot": scheduled.mirror_slot,
        "seed": scheduled.seed,
        "target_score": config.target_score,
        "agent_p0": scheduled.agent_p0,
        "agent_p1": scheduled.agent_p1,
        "winner": winner_name,
        "score_p0": env.match_score_p0,
        "score_p1": env.match_score_p1,
        "margin": abs(env.match_score_p0 - env.match_score_p1),
        "hands_played": hands_played,
        "turns_played": turns_played,
        "duration_s": round(time.perf_counter() - match_started, 6),
        "agent_stats": finalized_stats,
        "total_cost_usd": round(total_cost_usd, 8),
        "timestamp_utc": _utc_now_iso(),
    }


def run_match_tournament(
    config: TournamentConfig,
    *,
    agent_factory: Callable[..., Agent] | None = None,
    pricing_table: Mapping[str, ModelPricing] | None = None,
    on_match_complete: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run a resumable, thread-safe round-robin full-match tournament with JSONL tracing."""
    if agent_factory is None:
        from truco_bot.eval.benchmark import load_agent

        agent_factory = load_agent

    schedule = _build_schedule(config)
    recorder = _TournamentRecorder(
        config,
        total_scheduled_matches=len(schedule),
        pricing_table=pricing_table,
    )

    try:
        completed_ids = recorder.load_existing_progress()
        pending = [item for item in schedule if item.match_id not in completed_ids]

        if recorder.should_stop_for_user():
            return recorder.set_state("stopped_by_user")
        if pending and recorder.budget_exceeded():
            return recorder.set_state("stopped_by_budget")

        recorder.set_state("running")

        stop_state: str | None = None

        if config.workers == 1:
            for item in pending:
                if recorder.should_stop_for_user():
                    stop_state = "stopped_by_user"
                    break
                if recorder.budget_exceeded():
                    stop_state = "stopped_by_budget"
                    break
                match_record = _play_scheduled_match(item, config, recorder, agent_factory)
                if match_record is None:
                    stop_state = "stopped_by_user"
                    break
                status = recorder.record_match(match_record)
                if on_match_complete is not None:
                    on_match_complete(match_record, status)
        else:
            pending_iter = iter(pending)
            in_flight: set[concurrent.futures.Future[dict[str, Any] | None]] = set()
            with concurrent.futures.ThreadPoolExecutor(max_workers=config.workers) as executor:
                while True:
                    while len(in_flight) < config.workers and stop_state is None:
                        if recorder.should_stop_for_user():
                            stop_state = "stopped_by_user"
                            break
                        if recorder.budget_exceeded():
                            stop_state = "stopped_by_budget"
                            break
                        try:
                            next_item = next(pending_iter)
                        except StopIteration:
                            break
                        in_flight.add(
                            executor.submit(
                                _play_scheduled_match,
                                next_item,
                                config,
                                recorder,
                                agent_factory,
                            )
                        )

                    if not in_flight:
                        break

                    done, in_flight = concurrent.futures.wait(
                        in_flight,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for fut in done:
                        match_record = fut.result()
                        if match_record is None:
                            stop_state = "stopped_by_user"
                            continue
                        status = recorder.record_match(match_record)
                        if on_match_complete is not None:
                            on_match_complete(match_record, status)
                        if stop_state is None and recorder.should_stop_for_user():
                            stop_state = "stopped_by_user"
                        elif stop_state is None and recorder.budget_exceeded():
                            stop_state = "stopped_by_budget"

        if stop_state is None or (
            stop_state == "stopped_by_budget" and recorder.completed_matches >= len(schedule)
        ):
            final_state = "completed"
        else:
            final_state = stop_state

        return recorder.set_state(final_state)
    except Exception as exc:
        recorder.set_state("error", error_message=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        recorder.close()
