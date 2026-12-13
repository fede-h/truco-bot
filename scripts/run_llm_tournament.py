#!/usr/bin/env python3
"""Run a full-visibility round-robin Truco match tournament with live JSONL tracing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when executed directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from truco_bot.eval.match_tournament import TournamentConfig, run_match_tournament


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a round-robin full-match Truco tournament with live JSONL tracing."
    )
    parser.add_argument(
        "--agents",
        nargs="+",
        required=True,
        help="List of agent names (LLM presets, llm:<provider>/<model>, or baselines).",
    )
    parser.add_argument(
        "--matches-per-pair",
        type=int,
        default=20,
        help="Number of matches per unordered pair of agents (default: 20).",
    )
    parser.add_argument(
        "--target-score",
        type=int,
        choices=[15, 30],
        default=15,
        help="Target match score (15 or 30, default: 15).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master RNG seed for mirrored deal generation (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where turns.jsonl, hands.jsonl, matches.jsonl, and status.json are written.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Number of parallel match workers (default: 3).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=None,
        help="Optional USD budget cap; stops scheduling new matches once reached.",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default=None,
        help="Optional reasoning_effort override applied to LLM agent configs that support it.",
    )
    parser.add_argument(
        "--max-calls-per-match",
        type=int,
        default=None,
        help="Optional per-match LLM call limit per agent.",
    )
    return parser


def _print_match_progress(match_record: dict[str, Any], status: dict[str, Any]) -> None:
    completed = int(status["completed_matches"])
    total = int(status["total_scheduled_matches"])
    match_id = match_record["match_id"]
    p0 = match_record["agent_p0"]
    p1 = match_record["agent_p1"]
    s0 = int(match_record["score_p0"])
    s1 = int(match_record["score_p1"])
    winner = match_record["winner"]
    hands = int(match_record["hands_played"])
    turns = int(match_record["turns_played"])
    match_cost = float(match_record["total_cost_usd"])
    total_cost = float(status["total_estimated_cost_usd"])
    duration_s = float(match_record["duration_s"])
    print(
        f"[{completed:3d}/{total:<3d}] {match_id} | {p0} {s0}-{s1} {p1} | "
        f"winner={winner} | hands={hands} turns={turns} | "
        f"cost=${match_cost:.5f} (total=${total_cost:.5f}) | {duration_s:.2f}s",
        flush=True,
    )


def print_summary_table(status: dict[str, Any], output_dir: Path) -> None:
    print("\n" + "=" * 86, flush=True)
    print(
        f"TOURNAMENT SUMMARY | state={status['state']} | "
        f"matches={status['completed_matches']}/{status['total_scheduled_matches']} | "
        f"hands={status['total_hands']} | turns={status['total_turns']} | "
        f"cost=${float(status['total_estimated_cost_usd']):.5f}",
        flush=True,
    )
    print("=" * 86, flush=True)

    standings: dict[str, dict[str, Any]] = status.get("standings", {})
    ordered_standings = sorted(
        standings.items(),
        key=lambda item: (item[1]["wins"], item[1]["net_margin"], item[1]["avg_score"]),
        reverse=True,
    )
    print(
        f"{'Agent':<28} | {'W':>4} | {'L':>4} | {'Win %':>6} | {'Net Margin':>10} | {'Avg Score':>9}",
        flush=True,
    )
    print("-" * 76, flush=True)
    for name, st in ordered_standings:
        print(
            f"{name:<28} | {int(st['wins']):>4} | {int(st['losses']):>4} | "
            f"{float(st['win_rate']):>5.1f}% | {int(st['net_margin']):>+10d} | "
            f"{float(st['avg_score']):>9.2f}",
            flush=True,
        )

    health: dict[str, dict[str, Any]] = status.get("health", {})
    print(
        f"\n{'Agent':<28} | {'Calls':>6} | {'FB':>4} | {'FB %':>6} | {'Ret':>4} | "
        f"{'Mean ms':>8} | {'P95 ms':>8} | {'Cost USD':>9}",
        flush=True,
    )
    print("-" * 92, flush=True)
    for name, _ in ordered_standings:
        h = health.get(name, {})
        print(
            f"{name:<28} | {int(h.get('calls', 0)):>6} | {int(h.get('fallbacks', 0)):>4} | "
            f"{float(h.get('fallback_rate', 0.0)) * 100.0:>5.1f}% | "
            f"{int(h.get('retries', 0)):>4} | {float(h.get('mean_latency_ms', 0.0)):>8.1f} | "
            f"{float(h.get('p95_latency_ms', 0.0)):>8.1f} | "
            f"${float(h.get('cost_usd', 0.0)):>8.5f}",
            flush=True,
        )
    print(f"\nArtifacts written to: {output_dir.resolve()}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = TournamentConfig(
        agents=list(args.agents),
        matches_per_pair=args.matches_per_pair,
        target_score=args.target_score,
        seed=args.seed,
        output_dir=args.output_dir,
        workers=args.workers,
        max_usd=args.max_usd,
        max_calls_per_match=args.max_calls_per_match,
        reasoning_effort_override=args.reasoning_effort,
    )

    print(
        f"Starting tournament: agents={config.agents} | matches_per_pair={config.matches_per_pair} | "
        f"target_score={config.target_score} | workers={config.workers} | "
        f"max_usd={config.max_usd} | output_dir={config.output_dir}",
        flush=True,
    )

    status = run_match_tournament(config, on_match_complete=_print_match_progress)
    print_summary_table(status, config.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
