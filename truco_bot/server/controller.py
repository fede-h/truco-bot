import inspect
import time
from pathlib import Path
from typing import Any

from truco_bot.agents.base import Agent
from truco_bot.agents.baselines.equity import EquityAgent
from truco_bot.agents.baselines.heuristic import HeuristicAgent
from truco_bot.agents.baselines.random import RandomAgent
from truco_bot.agents.cfr.native_agent import NativeCFRAgent
from truco_bot.agents.llm.agent import LLMAgent
from truco_bot.agents.llm.config import HandSummary, MatchContext
from truco_bot.agents.llm.prompt import DEFAULT_MAX_HISTORY
from truco_bot.agents.llm.registry import (
    create_llm_agent,
    list_available_presets,
    resolve_agent_config,
)
from truco_bot.core.actions import Action
from truco_bot.core.match import MatchState, TrucoMatch
from truco_bot.core.state import GameState
from truco_bot.env.masking import get_action_mask
from truco_bot.env.obs import get_observation

_TRUCO_LEVEL_LABELS: dict[int, str] = {
    1: "Normal",
    2: "Truco",
    3: "Retruco",
    4: "Vale Cuatro",
}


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


def _is_llm_agent(agent: Agent | None) -> bool:
    return agent is not None and (isinstance(agent, LLMAgent) or hasattr(agent, "hand_reasoning"))


def discover_agents(models_dir: Path = Path("models")) -> list[str]:
    baselines = ["random", "heuristic", "equity"]
    models: list[str] = []
    if models_dir.is_dir():
        for p in models_dir.iterdir():
            if "_step_" in p.name:
                continue
            if (p.suffix == ".bin" and (models_dir / f"{p.name}.done").is_file()) or (
                p.suffix == ".pt" and p.is_file()
            ):
                models.append(p.stem)
    discovered = baselines + sorted(models)
    seen = set(discovered)
    for preset in list_available_presets():
        if preset not in seen:
            discovered.append(preset)
            seen.add(preset)
    return discovered


# ponytail: cache loaded checkpoint tables by path so starting a match doesn't re-read 1.4GB .bin
_AGENT_CACHE: dict[Path, Any] = {}


def _load_cached_cfr(path: Path, seed: int) -> NativeCFRAgent:
    agent = _AGENT_CACHE.get(path)
    if agent is None:
        agent = NativeCFRAgent.from_checkpoint(path, seed=seed)
        _AGENT_CACHE[path] = agent
    return NativeCFRAgent(table=agent.table, seed=seed, capacity=agent.capacity)


def instantiate_agent(name: str, seed: int | None = None) -> Agent:
    low = name.lower()
    agent_seed = seed if seed is not None else 42
    if low == "random":
        return RandomAgent(seed=agent_seed)
    elif low == "heuristic":
        return HeuristicAgent()
    elif low == "equity":
        return EquityAgent()
    elif low == "mccfr_1000m":
        p = Path("models/mccfr_plus_1000M.bin")
        if p.is_file():
            return _load_cached_cfr(p, agent_seed)
        raise ValueError(f"Unknown or unavailable agent: {name}")

    if name.startswith("llm:") or resolve_agent_config(name) is not None:
        return create_llm_agent(name, seed=agent_seed)

    if ".." in name or "/" in name or "\\" in name or "_step_" in name:
        raise ValueError(f"Unknown or unavailable agent: {name}")

    if name in discover_agents():
        bin_p = Path(f"models/{name}.bin")
        if bin_p.is_file():
            return _load_cached_cfr(bin_p, agent_seed)
        pt_p = Path(f"models/{name}.pt")
        if pt_p.is_file():
            from truco_bot.agents.deep_cfr.agent import DeepCFRAgent

            return DeepCFRAgent.from_checkpoint(pt_p, seed=agent_seed)

    raise ValueError(f"Unknown or unavailable agent: {name}")


class MatchSession:
    def __init__(
        self,
        mode: str = "human_vs_bot",
        bot_name: str = "heuristic",
        bot_1: str | None = None,
        target_score: int = 30,
        simulate_delay: bool = True,
        seed: int | None = None,
    ) -> None:
        self.mode = mode
        self.bot_name = bot_name
        self.bot_1_name = bot_1
        self.simulate_delay = simulate_delay
        self.delay_seconds = 0.5 if simulate_delay else 0.0
        self.seed = seed

        self.match = TrucoMatch(target_score=target_score, seed=seed)
        self._event_cursor = 0
        self._hand_history: list[HandSummary] = []
        self._hand_start_score_p0: int = 0
        self._hand_start_score_p1: int = 0
        self._hand_recorded: bool = False
        self._hand_event_start: int = 0

        if mode == "human_vs_bot":
            self.bot_agent = instantiate_agent(bot_name, seed=seed)
            self.bot_1_agent = None
            # If bot starts hand (mano == 1)
            self._advance_bot_if_needed()
        elif mode == "bot_vs_bot":
            b0_seed = seed if seed is not None else 42
            b1_seed = (seed + 1) if seed is not None else 43
            self.bot_agent = instantiate_agent(bot_name, seed=b0_seed)
            self.bot_1_agent = instantiate_agent(bot_1 or bot_name, seed=b1_seed)
        else:
            self.bot_agent = None
            self.bot_1_agent = None

    @property
    def has_llm_agent(self) -> bool:
        return _is_llm_agent(self.bot_agent) or _is_llm_agent(self.bot_1_agent)

    @property
    def needs_bot_turn(self) -> bool:
        return (
            self.mode == "human_vs_bot"
            and self.bot_agent is not None
            and not self.is_match_done
            and not self.is_hand_done
            and self.active_player == 1
        )

    @property
    def hand_history(self) -> tuple[HandSummary, ...]:
        return tuple(self._hand_history)

    @property
    def last_hand_reasoning(self) -> list[dict[str, Any]]:
        """Expose per-turn LLM reasoning ONLY after the current hand finishes."""
        if not self.is_hand_done:
            return []
        entries: list[dict[str, Any]] = []
        if self.mode == "human_vs_bot":
            agent = self.bot_agent
            if agent is not None and hasattr(agent, "hand_reasoning"):
                entries = [entry.to_dict() for entry in agent.hand_reasoning]
        elif self.mode == "bot_vs_bot":
            for player_idx, agent in ((0, self.bot_agent), (1, self.bot_1_agent)):
                if agent is not None and hasattr(agent, "hand_reasoning"):
                    for entry in agent.hand_reasoning:
                        item = entry.to_dict()
                        item["player"] = player_idx
                        entries.append(item)
        return entries

    def build_match_context(self, max_history: int = DEFAULT_MAX_HISTORY) -> MatchContext:
        history = tuple(self._hand_history[-max_history:]) if max_history > 0 else ()
        return MatchContext(
            target_score=self.match.state.target_score,
            match_score_p0=self.match.state.match_score_p0,
            match_score_p1=self.match.state.match_score_p1,
            hand_number=self.match.state.hand_index + 1,
            history=history,
        )

    def _record_hand_summary_if_done(self) -> None:
        if self._hand_recorded or not self.is_hand_done or self.match.current_hand is None:
            return
        hand = self.match.current_hand
        state = self.match.state

        delta_p0 = state.match_score_p0 - self._hand_start_score_p0
        delta_p1 = state.match_score_p1 - self._hand_start_score_p1

        if hand.envido_chain:
            chain_str = " -> ".join(a.name for a in hand.envido_chain)
            env_winner = 0 if hand.score_p0 > 0 else (1 if hand.score_p1 > 0 else None)
            env_pts = self.match._hand_envido_points
            if env_winner is not None:
                envido_summary = f"{chain_str} (P{env_winner} won +{env_pts})"
            else:
                envido_summary = chain_str
        else:
            envido_summary = "Not called"

        hand_events = self.match.events[self._hand_event_start :]
        last_action_name = next(
            (ev["action"] for ev in reversed(hand_events) if ev.get("type") == "action"),
            None,
        )
        level_label = _TRUCO_LEVEL_LABELS.get(hand.truco_level, f"Level {hand.truco_level}")
        if hand.winner is None:
            truco_summary = "Ended by Envido"
        elif last_action_name == Action.NO_QUIERO_TRUCO.name:
            truco_summary = f"{level_label} declined (P{hand.winner} won +{hand.points_won})"
        elif last_action_name == Action.IR_AL_MAZO.name:
            truco_summary = f"{level_label}, folded (P{hand.winner} won +{hand.points_won})"
        else:
            truco_summary = f"{level_label} (P{hand.winner} won +{hand.points_won})"

        if hand.winner is not None:
            winner = hand.winner
        elif state.match_winner is not None:
            winner = state.match_winner
        else:
            winner = 0 if delta_p0 >= delta_p1 else 1

        self._hand_history.append(
            HandSummary(
                hand_number=state.hand_index + 1,
                mano=state.mano,
                envido_summary=envido_summary,
                truco_summary=truco_summary,
                winner=winner,
                points_delta_p0=delta_p0,
                points_delta_p1=delta_p1,
                score_after_p0=state.match_score_p0,
                score_after_p1=state.match_score_p1,
            )
        )
        self._hand_recorded = True

    def _reset_agents_for_new_hand(self) -> None:
        if self.bot_agent is not None:
            self.bot_agent.reset()
        if self.bot_1_agent is not None:
            self.bot_1_agent.reset()

    def _get_agent_action(self, agent: Agent, player: int) -> Action:
        hand = self.match.current_hand
        if hand is None:
            raise RuntimeError("Hand is not active.")
        if hasattr(agent, "act_from_state"):
            act_fn = agent.act_from_state
            if _accepts_match_context(act_fn):
                return act_fn(hand, match_context=self.build_match_context())
            return act_fn(hand)
        obs = get_observation(hand, player)
        mask = get_action_mask(hand)
        return agent.act(obs, mask)

    def _step_match(self, action: Action) -> None:
        self.match.step(action)
        self._record_hand_summary_if_done()

    def _advance_bot_if_needed(self) -> None:
        if self.mode != "human_vs_bot" or self.bot_agent is None:
            return
        while not self.is_match_done:
            if self.is_hand_done:
                break
            if self.active_player == 1:
                if self.delay_seconds > 0:
                    time.sleep(self.delay_seconds)
                action = self._get_agent_action(self.bot_agent, player=1)
                self._step_match(action)
            else:
                break

    def apply_human_action(self, action: Action | str) -> MatchState:
        """Apply a single human action without running the bot's response yet."""
        if isinstance(action, str):
            action = Action[action]
        self._step_match(action)
        return self.match.state

    def advance_bot(self) -> MatchState:
        """Advance bot turns in human_vs_bot mode until human's turn or hand end."""
        self._advance_bot_if_needed()
        return self.match.state

    def step_action(self, action: Action | str) -> MatchState:
        self.apply_human_action(action)
        self._advance_bot_if_needed()
        return self.match.state

    def step_bot(self) -> MatchState:
        if self.mode != "bot_vs_bot":
            return self.match.state

        if self.is_match_done:
            return self.match.state

        if self.is_hand_done:
            self.next_hand()
            if self.is_match_done:
                return self.match.state

        active = self.active_player
        agent = self.bot_agent if active == 0 else self.bot_1_agent
        if agent is None:
            return self.match.state

        if self.delay_seconds > 0:
            time.sleep(self.delay_seconds)

        action = self._get_agent_action(agent, player=active)
        self._step_match(action)
        return self.match.state

    def deal_next_hand(self) -> GameState | None:
        """Reset agents and deal the next hand without advancing the bot yet."""
        self._reset_agents_for_new_hand()
        self._hand_start_score_p0 = self.match.state.match_score_p0
        self._hand_start_score_p1 = self.match.state.match_score_p1
        self._hand_recorded = False
        self._hand_event_start = len(self.match.events)
        return self.match.next_hand()

    def next_hand(self) -> GameState | None:
        hand = self.deal_next_hand()
        if self.mode == "human_vs_bot":
            self._advance_bot_if_needed()
        return hand

    def get_view(self, player: int = 0) -> dict[str, Any]:
        return self.match.get_view(player)

    @property
    def events(self) -> list[dict[str, Any]]:
        return self.match.events

    def pop_events(self) -> list[dict[str, Any]]:
        """Return only the events recorded since the previous WebSocket frame."""
        events = self.match.events
        if self._event_cursor > len(events):  # match was reset under us
            self._event_cursor = 0
        new_events = events[self._event_cursor :]
        self._event_cursor = len(events)
        return new_events

    @property
    def is_match_done(self) -> bool:
        return self.match.is_match_done

    @property
    def is_hand_done(self) -> bool:
        return self.match.is_hand_done

    @property
    def match_winner(self) -> int | None:
        return self.match.match_winner

    @property
    def active_player(self) -> int:
        return self.match.active_player
