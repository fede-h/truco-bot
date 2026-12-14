"""Showdown runner for head-to-head bot evaluation."""

import dataclasses
import random
import time
from collections.abc import Callable
from typing import Any

from truco_bot.agents.base import Agent
from truco_bot.core.actions import Action
from truco_bot.env.engine import TrucoHandEnv
from truco_bot.eval.config import ShowdownConfig

_TRUCO_CALLS = {Action.TRUCO, Action.RETRUCO, Action.VALE_CUATRO}


def _seed_agent(agent: Any, s: int) -> None:

    if hasattr(agent, "rng"):
        agent.rng = random.Random(s)
    elif hasattr(agent, "seed") and callable(agent.seed):
        agent.seed(s)


def _snapshot_telemetry(agent: Any) -> dict[str, int | float] | None:
    telemetry = getattr(agent, "telemetry", None)
    snapshot_fn = getattr(telemetry, "snapshot", None)
    if callable(snapshot_fn):
        return snapshot_fn().to_dict()
    return None


def _merge_telemetry(
    first: dict[str, int | float],
    second: dict[str, int | float],
) -> dict[str, int | float]:
    calls = int(first["calls"]) + int(second["calls"])
    input_tokens = int(first["input_tokens"]) + int(second["input_tokens"])
    output_tokens = int(first["output_tokens"]) + int(second["output_tokens"])
    total_latency_ms = float(first["total_latency_ms"]) + float(second["total_latency_ms"])
    retry_count = int(first["retry_count"]) + int(second["retry_count"])
    fallback_count = int(first["fallback_count"]) + int(second["fallback_count"])
    cached_tokens = int(first.get("cached_tokens", 0)) + int(second.get("cached_tokens", 0))
    reasoning_tokens = int(first.get("reasoning_tokens", 0)) + int(
        second.get("reasoning_tokens", 0)
    )
    parse_error_count = int(first.get("parse_error_count", 0)) + int(
        second.get("parse_error_count", 0)
    )
    provider_error_count = int(first.get("provider_error_count", 0)) + int(
        second.get("provider_error_count", 0)
    )
    truncation_count = int(first.get("truncation_count", 0)) + int(
        second.get("truncation_count", 0)
    )
    mean_latency_ms = total_latency_ms / calls if calls > 0 else 0.0
    denom = max(calls - retry_count, fallback_count)
    fallback_rate = fallback_count / denom if denom > 0 else 0.0
    return {
        "calls": calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_latency_ms": total_latency_ms,
        "mean_latency_ms": mean_latency_ms,
        "retry_count": retry_count,
        "fallback_count": fallback_count,
        "fallback_rate": fallback_rate,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
        "parse_error_count": parse_error_count,
        "provider_error_count": provider_error_count,
        "truncation_count": truncation_count,
    }


def _collect_llm_telemetry(
    cand_name: str,
    cand_agent: Agent,
    opp_name: str,
    opp_agent: Agent,
) -> dict[str, dict[str, int | float]]:
    telemetry: dict[str, dict[str, int | float]] = {}
    cand_snap = _snapshot_telemetry(cand_agent)
    if cand_snap is not None:
        telemetry[cand_name] = cand_snap

    if opp_agent is not cand_agent:
        opp_snap = _snapshot_telemetry(opp_agent)
        if opp_snap is not None:
            if opp_name in telemetry:
                telemetry[opp_name] = _merge_telemetry(telemetry[opp_name], opp_snap)
            else:
                telemetry[opp_name] = opp_snap

    return telemetry


class ShowdownRunner:
    """Runs head-to-head duplicate matches between a candidate and benchmark opponents"""

    def __init__(self, agent_loader: Callable[..., Agent] | None = None) -> None:
        if agent_loader is None:
            from truco_bot.eval.benchmark import load_agent

            self.agent_loader = load_agent
        else:
            self.agent_loader = agent_loader

    def _load(self, name: str, *, max_calls: int | None = None) -> Agent:
        agent: Agent
        if max_calls is not None:
            try:
                agent = self.agent_loader(name, max_calls=max_calls)
            except TypeError:
                try:
                    agent = self.agent_loader(name)
                except TypeError:
                    agent = self.agent_loader(name, None)
        else:
            try:
                agent = self.agent_loader(name)
            except TypeError:
                agent = self.agent_loader(name, None)

        cfg = getattr(agent, "config", None)
        if (
            max_calls is not None
            and dataclasses.is_dataclass(cfg)
            and hasattr(cfg, "max_calls")
            and cfg.max_calls != max_calls
        ):
            agent.config = dataclasses.replace(cfg, max_calls=max_calls)
        return agent

    def _run_single_match(
        self,
        p0_agent: Agent,
        p1_agent: Agent,
        env: TrucoHandEnv,
        seed: int,
        candidate_role: int,
        track_bluff: bool,
        stats: dict[str, float],
    ) -> int:
        env.reset(seed=seed)
        p0_agent.reset()
        p1_agent.reset()

        while not env.state.is_hand_done:
            active = env.state.active_player
            agent = p0_agent if active == 0 else p1_agent

            t0 = time.perf_counter() if active == candidate_role else 0.0
            action = (
                agent.act_from_state(env.state)
                if hasattr(agent, "act_from_state")
                else agent.act(env.get_obs(active), env.get_mask())
            )
            if active == candidate_role:
                stats["decisions"] += 1
                stats["total_time_ms"] += (time.perf_counter() - t0) * 1000.0
                if track_bluff and action in _TRUCO_CALLS:
                    stats["truco_calls"] += 1
                    highest_rank = max((c.truco_rank for c in env.state.hands[active]), default=0)
                    if highest_rank < 10:
                        stats["bluff_calls"] += 1

            env.step(action)

        p0_total = env.state.score_p0 + (env.state.points_won if env.state.winner == 0 else 0)
        p1_total = env.state.score_p1 + (env.state.points_won if env.state.winner == 1 else 0)
        return p0_total - p1_total

    def run_showdown(self, config: ShowdownConfig) -> dict[str, dict[str, Any]]:
        """Run duplicate matches against all configured opponents"""
        results: dict[str, dict[str, Any]] = {}
        env = TrucoHandEnv()

        for opp_name in config.opponents:
            cand_agent = self._load(config.candidate, max_calls=config.max_calls)
            opp_agent = self._load(opp_name, max_calls=config.max_calls)

            wins = 0
            losses = 0
            draws = 0
            net_points = 0
            stats: dict[str, float] = {
                "decisions": 0.0,
                "total_time_ms": 0.0,
                "truco_calls": 0.0,
                "bluff_calls": 0.0,
            }

            rng = random.Random(config.seed)
            for _ in range(config.n_matches):
                match_seed = rng.randint(0, 2**31 - 1)
                s0 = (match_seed * 2) & 0x7FFFFFFF
                s1 = (match_seed * 2 + 1) & 0x7FFFFFFF

                # Match A: Candidate as P0, Opponent as P1
                random.seed(match_seed)
                _seed_agent(cand_agent, s0)
                _seed_agent(opp_agent, s1)
                d_A = self._run_single_match(
                    p0_agent=cand_agent,
                    p1_agent=opp_agent,
                    env=env,
                    seed=match_seed,
                    candidate_role=0,
                    track_bluff=config.track_bluff,
                    stats=stats,
                )

                # Match B: Opponent as P0, Candidate as P1
                random.seed(match_seed)
                _seed_agent(opp_agent, s0)
                _seed_agent(cand_agent, s1)
                d_B = self._run_single_match(
                    p0_agent=opp_agent,
                    p1_agent=cand_agent,
                    env=env,
                    seed=match_seed,
                    candidate_role=1,
                    track_bluff=config.track_bluff,
                    stats=stats,
                )

                delta = d_A - d_B
                net_points += delta
                if delta > 0:
                    wins += 1
                elif delta < 0:
                    losses += 1
                else:
                    draws += 1

            win_rate = float((wins / config.n_matches) * 100.0)
            avg_delta = float(net_points / config.n_matches)
            bluff_frequency = (
                float(stats["bluff_calls"] / stats["truco_calls"])
                if stats["truco_calls"] > 0
                else 0.0
            )
            avg_time_ms = (
                float(stats["total_time_ms"] / stats["decisions"])
                if stats["decisions"] > 0
                else 0.0
            )

            matchup_result: dict[str, Any] = {
                "wins": wins,
                "losses": losses,
                "draws": draws,
                "win_rate": win_rate,
                "net_points": net_points,
                "avg_delta": avg_delta,
                "bluff_frequency": bluff_frequency,
                "avg_time_ms": avg_time_ms,
            }
            llm_telemetry = _collect_llm_telemetry(
                config.candidate, cand_agent, opp_name, opp_agent
            )
            if llm_telemetry:
                matchup_result["llm_telemetry"] = llm_telemetry

            results[opp_name] = matchup_result

        return results
