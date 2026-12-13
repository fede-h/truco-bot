import pytest
from truco_bot.agents.heuristic import HeuristicAgent
from truco_bot.agents.random import RandomAgent
from truco_bot.env.engine import TrucoHandEnv
from truco_bot.eval.arena import _run_single_match, play_duplicate_match


def test_arena_single_match_points_won():
    env = TrucoHandEnv()
    p0 = HeuristicAgent()
    p1 = RandomAgent()
    
    # Run a single match and check that points_won are properly accounted for in the return value
    env.reset(seed=42)
    delta = _run_single_match(p0, p1, env, seed=42)
    
    # Check that return value corresponds to (score_p0 + points_won_p0) - (score_p1 + points_won_p1)
    p0_total = env.state.score_p0 + (env.state.points_won if env.state.winner == 0 else 0)
    p1_total = env.state.score_p1 + (env.state.points_won if env.state.winner == 1 else 0)
    expected_delta = p0_total - p1_total
    
    assert delta == expected_delta


def test_duplicate_match_includes_truco():
    env = TrucoHandEnv()
    p0 = HeuristicAgent()
    p1 = HeuristicAgent()
    
    # Duplicate match between symmetric heuristic agents should be 0 net points
    res = play_duplicate_match(p0, p1, env, seed=42)
    assert res == 0
