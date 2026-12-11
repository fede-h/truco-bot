from collections.abc import Iterator
from typing import Any

import pytest

from truco_bot.agents.llm.config import HandSummary, MatchContext
from truco_bot.agents.llm.port import LLMMessage
from truco_bot.agents.llm.prompt import (
    SYSTEM_PROMPT,
    PromptBuilder,
    build_corrective_message,
)
from truco_bot.core.actions import Action
from truco_bot.core.card import Card, Suit, create_card
from truco_bot.core.state import GameState, create_initial_hand_state, step


class _TrapHands(list[list[Card]]):
    """List wrapper that fails immediately if the opponent's private hand is indexed."""

    def __init__(self, hands: list[list[Card]], forbidden_index: int) -> None:
        super().__init__(hands)
        self._forbidden_index = forbidden_index

    def __getitem__(self, index: Any) -> Any:
        if index == self._forbidden_index:
            raise AssertionError(f"Private hand leakage: accessed hands[{index}]")
        return super().__getitem__(index)

    def __iter__(self) -> Iterator[list[Card]]:
        raise AssertionError("Private hand leakage: iterated over all hands")


def _sample_state() -> GameState:
    p0_hand = [
        create_card(7, Suit.ESPADAS),
        create_card(6, Suit.ESPADAS),
        create_card(4, Suit.BASTOS),
    ]
    p1_hand = [
        create_card(1, Suit.BASTOS),
        create_card(12, Suit.OROS),
        create_card(5, Suit.COPAS),
    ]
    return create_initial_hand_state([p0_hand, p1_hand], mano=0, max_score=30)


class TestSystemPromptRulesParity:
    def test_system_prompt_is_fixed_non_empty_string(self) -> None:
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 500

    def test_system_prompt_covers_core_rules_and_json_schema(self) -> None:
        lower = SYSTEM_PROMPT.lower()
        # Deck & hierarchy
        assert "40" in lower
        assert "1 de espadas" in lower
        assert "1 de bastos" in lower
        assert "7 de espadas" in lower
        assert "7 de oros" in lower
        # No Flor
        assert "no flor" in lower or "flor is not" in lower
        # Parda rules
        assert "parda" in lower
        assert "mano" in lower
        # Envido & Falta Envido malas/buenas
        assert "envido" in lower
        assert "real_envido" in lower
        assert "falta_envido" in lower
        assert "malas" in lower
        assert "buenas" in lower
        # Truco escalation & mazo
        assert "truco" in lower
        assert "retruco" in lower
        assert "vale_cuatro" in lower
        assert "ir_al_mazo" in lower
        # PLAY_CARD_DOWN equivalence
        assert "play_card_down" in lower
        # Strict JSON schema
        assert '"action"' in SYSTEM_PROMPT
        assert '"reasoning"' in SYSTEM_PROMPT


class TestZeroPrivateCardLeakage:
    def test_opponent_cards_never_appear_in_user_prompt(self) -> None:
        state = _sample_state()
        builder = PromptBuilder()

        messages_p0 = builder.build_messages(state, player=0)
        assert len(messages_p0) == 2
        assert messages_p0[0] == LLMMessage(role="system", content=SYSTEM_PROMPT)
        assert messages_p0[1].role == "user"

        user_text = messages_p0[1].content
        for card in state.hands[0]:
            assert str(card) in user_text
        for opp_card in state.hands[1]:
            assert str(opp_card) not in user_text

    def test_opponent_hand_slot_is_never_accessed(self) -> None:
        state = _sample_state()
        state.hands = _TrapHands(state.hands, forbidden_index=1)
        builder = PromptBuilder()

        messages = builder.build_messages(state, player=0)
        assert len(messages) == 2

    def test_leakage_absent_across_tricks_and_face_down_plays(self) -> None:
        state = _sample_state()
        # P0 plays 4 de Bastos (idx 2), P1 plays 1 de Bastos face-down (idx 0)
        state = step(state, Action.PLAY_CARD_2)
        state = step(state, Action.PLAY_CARD_DOWN_0)
        # P1 won trick 1 with 1 de Bastos -> P1 leads trick 2
        assert state.current_trick == 1
        assert state.active_player == 1

        # P1 plays 12 de Oros (idx 0 of remaining [12 Oros, 5 Copas])
        state = step(state, Action.PLAY_CARD_0)
        assert state.active_player == 0

        # Trap P1's remaining private card (5 de Copas)
        private_opp_card = state.hands[1][0]
        assert str(private_opp_card) == "5 de Copas"
        state.hands = _TrapHands(state.hands, forbidden_index=1)

        user_text = PromptBuilder().build_messages(state, player=0)[1].content
        # Publicly played opponent cards ARE visible
        assert "1 de Bastos" in user_text
        assert "12 de Oros" in user_text
        # Unplayed private opponent card MUST NOT appear
        assert "5 de Copas" not in user_text


class TestNoPrecomputedEnvido:
    def test_does_not_include_precomputed_envido_score_33(self) -> None:
        state = _sample_state()
        # P0 holds 7 de Espadas + 6 de Espadas -> Envido = 33
        user_text = PromptBuilder().build_messages(state, player=0)[1].content

        assert "7 de Espadas" in user_text
        assert "6 de Espadas" in user_text
        assert "4 de Bastos" in user_text
        assert "33" not in user_text
        assert "envido score" not in user_text.lower()

    def test_does_not_include_precomputed_envido_score_28(self) -> None:
        p0_hand = [
            create_card(5, Suit.OROS),
            create_card(3, Suit.OROS),
            create_card(12, Suit.COPAS),
        ]
        p1_hand = [
            create_card(1, Suit.ESPADAS),
            create_card(2, Suit.BASTOS),
            create_card(4, Suit.ESPADAS),
        ]
        state = create_initial_hand_state([p0_hand, p1_hand], mano=0)
        user_text = PromptBuilder().build_messages(state, player=0)[1].content

        assert "28" not in user_text
        assert "5 de Oros" in user_text
        assert "3 de Oros" in user_text
        assert "12 de Copas" in user_text

    def test_already_played_card_shown_for_envido_response_without_precomputing(self) -> None:
        state = _sample_state()
        # P0 leads Trick 1 with 7 de Espadas (idx 0), P1 responds with ENVIDO
        state = step(state, Action.PLAY_CARD_0)
        state = step(state, Action.ENVIDO)
        assert state.active_player == 0
        assert state.pending_envido_response is True

        user_text = PromptBuilder().build_messages(state, player=0)[1].content
        # All 3 dealt cards of P0 must be visible (7 de Espadas on table + 6 Espadas, 4 Bastos)
        assert "7 de Espadas" in user_text
        assert "6 de Espadas" in user_text
        assert "4 de Bastos" in user_text
        # Still never precomputed
        assert "33" not in user_text
        assert "QUIERO_ENVIDO" in user_text
        assert "NO_QUIERO_ENVIDO" in user_text


class TestCardIndexAnnotation:
    def test_annotates_card_indices_accurately_across_all_three_tricks(self) -> None:
        builder = PromptBuilder()
        p0_hand = [
            create_card(1, Suit.ESPADAS),  # rank 14
            create_card(7, Suit.OROS),  # rank 11
            create_card(4, Suit.COPAS),  # rank 1
        ]
        p1_hand = [
            create_card(4, Suit.BASTOS),  # rank 1
            create_card(1, Suit.BASTOS),  # rank 13
            create_card(5, Suit.OROS),  # rank 2
        ]
        state = create_initial_hand_state([p0_hand, p1_hand], mano=0)

        # Trick 1: 3 cards
        t1_text = builder.build_messages(state, player=0)[1].content
        assert "PLAY_CARD_0 (1 de Espadas)" in t1_text
        assert "PLAY_CARD_DOWN_0 (1 de Espadas)" in t1_text
        assert "PLAY_CARD_1 (7 de Oros)" in t1_text
        assert "PLAY_CARD_DOWN_1 (7 de Oros)" in t1_text
        assert "PLAY_CARD_2 (4 de Copas)" in t1_text
        assert "PLAY_CARD_DOWN_2 (4 de Copas)" in t1_text

        # P0 plays idx 0 (1 de Espadas), P1 plays idx 0 (4 de Bastos) -> P0 wins Trick 1
        state = step(state, Action.PLAY_CARD_0)
        state = step(state, Action.PLAY_CARD_0)
        assert state.current_trick == 1
        assert state.active_player == 0

        # Trick 2: hand shifted -> [7 de Oros, 4 de Copas]
        t2_text = builder.build_messages(state, player=0)[1].content
        assert "PLAY_CARD_0 (7 de Oros)" in t2_text
        assert "PLAY_CARD_DOWN_0 (7 de Oros)" in t2_text
        assert "PLAY_CARD_1 (4 de Copas)" in t2_text
        assert "PLAY_CARD_DOWN_1 (4 de Copas)" in t2_text
        assert "PLAY_CARD_2" not in t2_text
        assert "PLAY_CARD_DOWN_2" not in t2_text

        # P0 plays idx 0 (7 de Oros), P1 plays idx 0 (1 de Bastos) -> P1 wins Trick 2
        state = step(state, Action.PLAY_CARD_0)
        state = step(state, Action.PLAY_CARD_0)
        # P1 leads Trick 3 with 5 de Oros (idx 0)
        state = step(state, Action.PLAY_CARD_0)
        assert state.current_trick == 2
        assert state.active_player == 0

        # Trick 3: 1 card left -> [4 de Copas] at index 0
        t3_text = builder.build_messages(state, player=0)[1].content
        assert "PLAY_CARD_0 (4 de Copas)" in t3_text
        assert "PLAY_CARD_DOWN_0 (4 de Copas)" in t3_text
        assert "PLAY_CARD_1" not in t3_text
        assert "PLAY_CARD_2" not in t3_text


class TestMatchContextAndHistory:
    def test_single_hand_mode_when_match_context_is_none(self) -> None:
        state = _sample_state()
        user_text = PromptBuilder().build_messages(state, player=0, match_context=None)[1].content

        assert "Recent hands" not in user_text
        assert "30" in user_text

    def test_match_context_renders_scores_and_history_from_player_perspective(self) -> None:
        state = _sample_state()
        state.active_player = 1
        history = (
            HandSummary(
                hand_number=1,
                mano=0,
                envido_summary="P0 ENVIDO -> P1 QUIERO -> P0 won (+2)",
                truco_summary="P1 TRUCO -> P0 NO_QUIERO -> P1 won (+1)",
                winner=1,
                points_delta_p0=2,
                points_delta_p1=1,
                score_after_p0=2,
                score_after_p1=1,
            ),
        )
        ctx = MatchContext(
            target_score=15,
            match_score_p0=2,
            match_score_p1=1,
            hand_number=2,
            history=history,
        )

        user_text = PromptBuilder().build_messages(state, player=1, match_context=ctx)[1].content
        assert "You 1 - Opponent 2" in user_text
        assert "target: 15" in user_text
        assert "Hand #2" in user_text
        assert "Hand 1" in user_text
        assert "P0 ENVIDO -> P1 QUIERO -> P0 won (+2)" in user_text
        assert "P1 TRUCO -> P0 NO_QUIERO -> P1 won (+1)" in user_text

    def test_history_is_capped_to_last_n_hands(self) -> None:
        state = _sample_state()
        history = tuple(
            HandSummary(
                hand_number=i,
                mano=i % 2,
                envido_summary="Not called",
                truco_summary=f"Hand {i} truco outcome",
                winner=i % 2,
                points_delta_p0=1 if i % 2 == 0 else 0,
                points_delta_p1=1 if i % 2 == 1 else 0,
                score_after_p0=i // 2,
                score_after_p1=(i + 1) // 2,
            )
            for i in range(1, 26)
        )
        ctx = MatchContext(
            target_score=30,
            match_score_p0=12,
            match_score_p1=13,
            hand_number=26,
            history=history,
        )

        builder = PromptBuilder(max_history=15)
        user_text = builder.build_messages(state, player=0, match_context=ctx)[1].content

        # Hands 11..25 present, hands 1..10 omitted
        assert "Hand 11 truco outcome" in user_text
        assert "Hand 25 truco outcome" in user_text
        assert "Hand 10 truco outcome" not in user_text
        assert "Hand 1 truco outcome" not in user_text


class TestPendingResponsesAndCorrectiveHelper:
    def test_pending_truco_response_rendering(self) -> None:
        state = _sample_state()
        state = step(state, Action.TRUCO)
        assert state.active_player == 1
        assert state.pending_truco_response is True

        user_text = PromptBuilder().build_messages(state, player=1)[1].content
        assert "PENDING TRUCO RESPONSE" in user_text
        assert "QUIERO_TRUCO" in user_text
        assert "NO_QUIERO_TRUCO" in user_text
        assert "RETRUCO" in user_text
        assert "IR_AL_MAZO" in user_text

    def test_build_corrective_message_with_and_without_hand(self) -> None:
        hand = [create_card(7, Suit.ESPADAS), create_card(4, Suit.BASTOS)]
        legal = [Action.PLAY_CARD_0, Action.PLAY_CARD_1, Action.TRUCO]

        msg = build_corrective_message(
            reason="Illegal action 'FLOR'",
            legal_actions=legal,
            hand=hand,
        )
        assert msg.role == "user"
        assert "Illegal action 'FLOR'" in msg.content
        assert "PLAY_CARD_0 (7 de Espadas)" in msg.content
        assert "PLAY_CARD_1 (4 de Bastos)" in msg.content
        assert "TRUCO" in msg.content
        assert '"action"' in msg.content

        msg_no_hand = build_corrective_message(
            reason="Invalid JSON",
            legal_actions=[Action.QUIERO_ENVIDO, Action.NO_QUIERO_ENVIDO],
        )
        assert msg_no_hand.role == "user"
        assert "Invalid JSON" in msg_no_hand.content
        assert "QUIERO_ENVIDO" in msg_no_hand.content
        assert "NO_QUIERO_ENVIDO" in msg_no_hand.content

    def test_build_messages_raises_on_invalid_player(self) -> None:
        state = _sample_state()
        with pytest.raises(ValueError, match="player"):
            PromptBuilder().build_messages(state, player=2)
