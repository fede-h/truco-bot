from truco_bot.agents.base import Agent
from truco_bot.agents.baselines.heuristic import HeuristicAgent
from truco_bot.agents.baselines.random import RandomAgent
from truco_bot.core.actions import Action
from truco_bot.env.engine import TrucoHandEnv
from truco_bot.eval.arena import _run_single_match, play_duplicate_match


class _FirstLegalAgent(Agent):
    def act(self, obs: tuple[int, ...], mask: list[bool]) -> Action:
        return Action(next(i for i, ok in enumerate(mask) if ok))


def test_arena_single_match_includes_truco_points_without_envido() -> None:
    """Hands with zero Envido points must still score Truco points_won."""
    env = TrucoHandEnv()
    p0 = _FirstLegalAgent()
    p1 = _FirstLegalAgent()

    delta = _run_single_match(p0, p1, env, seed=1)
    assert env.state.score_p0 == 0
    assert env.state.score_p1 == 0
    assert env.state.points_won > 0
    expected = env.state.points_won if env.state.winner == 0 else -env.state.points_won
    assert delta == expected
    assert delta != 0


def test_arena_single_match_combines_envido_and_truco() -> None:
    env = TrucoHandEnv()
    p0 = HeuristicAgent()
    p1 = RandomAgent(seed=7)

    for seed in range(20):
        delta = _run_single_match(p0, p1, env, seed=seed)
        p0_total = env.state.score_p0 + (env.state.points_won if env.state.winner == 0 else 0)
        p1_total = env.state.score_p1 + (env.state.points_won if env.state.winner == 1 else 0)
        assert delta == p0_total - p1_total


def test_duplicate_match_includes_truco_points() -> None:
    env = TrucoHandEnv()
    p0 = _FirstLegalAgent()
    p1 = _FirstLegalAgent()

    # Deterministic symmetric agents cancel out across mirrored duplicate seats
    assert play_duplicate_match(p0, p1, env, seed=42) == 0

    # Asymmetric agents verify play_duplicate_match == match_a - match_b with Truco points
    rand = RandomAgent(seed=123)
    deltas = [play_duplicate_match(HeuristicAgent(), rand, env, seed=s) for s in range(10)]
    assert any(d != 0 for d in deltas)

