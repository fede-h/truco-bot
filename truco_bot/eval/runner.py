"""CLI runner for declarative showdown experiments."""

import argparse
from typing import Any

from truco_bot.eval.config import ShowdownConfig
from truco_bot.eval.showdown import ShowdownRunner


def format_showdown_summary(
    candidate: str,
    results: dict[str, dict[str, Any]],
) -> str:
    """Format showdown results and optional LLM telemetry into a readable table."""
    lines = [f"\n--- Showdown Results for {candidate} ---"]
    for opp, metrics in results.items():
        lines.append(
            f"{opp:<15} | Win Rate: {metrics['win_rate']:>5.1f}% | "
            f"Net Pts: {metrics['net_points']:>4} | "
            f"Avg Δ: {metrics['avg_delta']:>6.2f} | "
            f"Bluff: {metrics['bluff_frequency']:>4.2f} | "
            f"Latency: {metrics['avg_time_ms']:.2f}ms"
        )
        llm_telemetry = metrics.get("llm_telemetry")
        if llm_telemetry:
            for agent_name, snap in llm_telemetry.items():
                fallback_pct = float(snap["fallback_rate"]) * 100.0
                lines.append(
                    f"  [LLM: {agent_name}] calls={snap['calls']} | "
                    f"tokens={snap['input_tokens']}in/{snap['output_tokens']}out | "
                    f"mean_latency={snap['mean_latency_ms']:.1f}ms | "
                    f"retries={snap['retry_count']} | "
                    f"fallbacks={snap['fallback_count']} ({fallback_pct:.1f}%)"
                )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run declarative Truco agent showdowns.")
    parser.add_argument("--config", "-c", type=str, required=True, help="Path to YAML config file")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=None,
        help="Optional hard cap on LLM API calls per agent",
    )
    args = parser.parse_args()

    config = ShowdownConfig.from_yaml(args.config)
    if args.max_calls is not None:
        data = config.to_dict()
        data["max_calls"] = args.max_calls
        config = ShowdownConfig.from_dict(data)

    runner = ShowdownRunner()
    results = runner.run_showdown(config)
    print(format_showdown_summary(config.candidate, results))


if __name__ == "__main__":
    main()
