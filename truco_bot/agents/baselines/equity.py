import pickle
from pathlib import Path
from random import choice
from typing import Any

from truco_bot.agents.base import Agent
from truco_bot.core.actions import Action
from truco_bot.env.obs import ID_TO_CARD

_EQUITY_LOOKUP_PATH = Path(__file__).resolve().parents[2] / "core" / "lookup" / "equity.pkl"
_equity_lookup: dict[Any, Any] | None = None


def _get_equity_lookup() -> dict[Any, Any]:
    global _equity_lookup
    if _equity_lookup is None:
        with _EQUITY_LOOKUP_PATH.open("rb") as file:
            _equity_lookup = pickle.load(file)
    return _equity_lookup


class EquityAgent(Agent):
    def __init__(self, lookup: dict[Any, Any] | None = None) -> None:
        self._lookup = lookup if lookup is not None else _get_equity_lookup()

    def act(self, obs: tuple[int, ...], mask: list[bool]) -> Action:
        valids = [i for i, is_legal in enumerate(mask) if is_legal]
        card_ids = [i for i in obs[:3] if i in ID_TO_CARD]
        # If player already led a card on trick 0, recover it from table (obs[3])
        if len(card_ids) < 3 and obs[3] in ID_TO_CARD:
            card_ids.append(obs[3])

        if len(card_ids) == 3:
            hand = frozenset([ID_TO_CARD[i] for i in card_ids])
            is_mano = obs[10] == obs[11]

            if mask[Action.ENVIDO.value]:
                if self._lookup[hand][is_mano] > 0.65:
                    return Action.ENVIDO
                else:
                    return Action(choice(valids))
            elif mask[Action.QUIERO_ENVIDO.value]:
                if self._lookup[hand][is_mano] > 0.65:
                    return Action.QUIERO_ENVIDO
                else:
                    return Action.NO_QUIERO_ENVIDO

        return Action(choice(valids))
