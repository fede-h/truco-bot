"""Fixed Argentine Truco system prompt and leak-free PromptBuilder."""

from collections.abc import Sequence

from truco_bot.agents.llm.config import HandSummary, MatchContext
from truco_bot.agents.llm.port import LLMMessage
from truco_bot.core.actions import Action, is_card_action
from truco_bot.core.card import Card
from truco_bot.core.rules import calculate_falta_envido_points
from truco_bot.core.state import GameState, get_legal_actions

DEFAULT_MAX_HISTORY = 15

SYSTEM_PROMPT: str = """\
You are playing 1v1 Argentine Truco. Follow the exact rules below and choose one legal action.

DECK & TRUCO CARD HIERARCHY (40-card Spanish deck: 1-7, 10, 11, 12 in Espadas, Bastos, Oros, Copas; no 8s or 9s):
From strongest (rank 14) to weakest (rank 1); equal ranks tie (parda):
- 14: 1 de Espadas (Ancho de Espadas)
- 13: 1 de Bastos (Ancho de Bastos)
- 12: 7 de Espadas
- 11: 7 de Oros
- 10: all 3s
- 9: all 2s
- 8: 1 de Copas, 1 de Oros (Anchos falsos)
- 7: all 12s
- 6: all 11s
- 5: all 10s
- 4: 7 de Copas, 7 de Bastos
- 3: all 6s
- 2: all 5s
- 1: all 4s

NO FLOR:
- Flor is not played in this variant.

TRICKS & PARDA (TIE) RULES (3 tricks per hand):
- Mano leads Trick 1; the winner of each trick leads the next (on a tie, the previous leader leads again).
- First player to win 2 tricks wins the hand.
- Trick 1 parda (tie): whoever wins Trick 2 wins the hand.
- Trick 1 and Trick 2 both parda: whoever wins Trick 3 wins the hand.
- All 3 tricks parda: Mano wins the hand.
- Trick 1 won and Trick 2 parda: Trick 1 winner wins the hand.
- Trick 1 and Trick 2 split (1-1) and Trick 3 parda: Trick 1 winner wins the hand.

ENVIDO RULES:
- Calculate your own Envido from ALL 3 of your dealt cards (including any card you already played in Trick 1).
- Card values for Envido: 10, 11, 12 count as 0; 1 through 7 count as face value.
- 2 cards of the same suit: 20 + sum of their Envido values (max 33 with 7+6).
- 3 cards of the same suit: 20 + sum of the highest 2 Envido values.
- All 3 cards of different suits: highest single card's Envido value (max 7).
- Envido tie: Mano wins.
- Timing: Envido can only be opened in Trick 1 before both players have played a card in Trick 1, before Envido is resolved, and before Truco is called (calling Truco closes Envido in this engine).
- Calls & chaining limits:
  - Opening calls: ENVIDO (2 pts), REAL_ENVIDO (3 pts), FALTA_ENVIDO.
  - FALTA_ENVIDO is the maximum all-in escalation raise (NEVER a fold — use NO_QUIERO_ENVIDO to decline/fold).
  - At most 2 ENVIDO calls may appear in the chain, followed optionally by REAL_ENVIDO and/or FALTA_ENVIDO.
  - After REAL_ENVIDO, only QUIERO_ENVIDO, NO_QUIERO_ENVIDO, or FALTA_ENVIDO are legal.
  - After FALTA_ENVIDO, only QUIERO_ENVIDO or NO_QUIERO_ENVIDO are legal.
- Scoring:
  - Accepted non-Falta Envido (QUIERO_ENVIDO) awards the sum of calls in the chain (ENVIDO=2, REAL_ENVIDO=3).
  - Declined (NO_QUIERO_ENVIDO): if only 1 call was made (including direct FALTA_ENVIDO), caller wins 1 pt; if escalated, caller wins ONLY the sum of all prior calls before the declined raise (minimum 1 pt), NEVER the Falta stake.
- Falta Envido (applies ONLY when accepted via QUIERO_ENVIDO; malas / buenas):
  - If declined via NO_QUIERO_ENVIDO, the Falta Envido formula does NOT apply — caller wins ONLY the sum of prior calls before FALTA_ENVIDO (or 1 pt if FALTA_ENVIDO was opened directly).
  - Malas threshold = target_score // 2 (15 in a 30-point match; 7 in a 15-point match).
  - If BOTH players are in malas (score < target_score // 2): winner receives target_score - winner_score (wins the match immediately).
  - If EITHER player is in buenas (score >= target_score // 2): winner receives target_score - max(score_p0, score_p1).

TRUCO ESCALATION & MAZO:
- Base hand value is 1 point.
- TRUCO raises the hand to 2 points (if declined via NO_QUIERO_TRUCO, caller wins 1 pt).
- RETRUCO raises the hand to 3 points (only callable by the player who did not call TRUCO; if declined, caller wins 2 pts).
- VALE_CUATRO raises the hand to 4 points (only callable by the player who did not call RETRUCO; if declined, caller wins 3 pts).
- IR_AL_MAZO concedes the hand immediately; opponent wins the current accepted Truco stake (1, 2, 3, or 4 pts).

PLAY_CARD_DOWN EQUIVALENCE:
- In this engine, PLAY_CARD_DOWN_0/1/2 is mechanically equivalent to PLAY_CARD_0/1/2: it plays card index i from your current remaining hand and compares normally by Truco rank.

OUTPUT FORMAT:
- Respond with ONLY a single JSON object (no markdown fences, no extra text):
  {"action": "<EXACT_ACTION_NAME>", "reasoning": "<brief rationale>"}
- "<EXACT_ACTION_NAME>" must match one of the listed legal action names exactly."""

_SYSTEM_MESSAGE = LLMMessage(role="system", content=SYSTEM_PROMPT)

_TRUCO_LEVEL_NAMES: dict[int, str] = {
    1: "Normal (1 pt)",
    2: "Truco (2 pts)",
    3: "Retruco (3 pts)",
    4: "Vale Cuatro (4 pts)",
}


def _format_action(action: Action, hand: Sequence[Card] | None) -> str:
    if is_card_action(action) and hand is not None:
        idx = action.value % 3
        if idx < len(hand):
            return f"{action.name} ({hand[idx]})"
    return action.name


def _player_label(actor: int, viewer: int) -> str:
    return "You" if actor == viewer else "Opponent"


def _trick_result_label(res: int, viewer: int) -> str:
    if res == 0:
        return "Parda (tie)"
    winner = 0 if res == 1 else 1
    return "You won" if winner == viewer else "Opponent won"


def _envido_accept_points(envido_chain: Sequence[Action]) -> int:
    """Return points awarded for accepting a non-Falta Envido chain."""
    pts = 0
    for call in envido_chain:
        if call == Action.ENVIDO:
            pts += 2
        elif call == Action.REAL_ENVIDO:
            pts += 3
    return pts


def _envido_decline_points(envido_chain: Sequence[Action]) -> int:
    """Return exact points awarded to the caller if NO_QUIERO_ENVIDO is chosen."""
    if len(envido_chain) <= 1:
        return 1
    pts = _envido_accept_points(envido_chain[:-1])
    return pts if pts > 0 else 1


def _format_falta_envido_stake(my_score: int, opp_score: int, target_score: int) -> str:
    """Format the exact accepted FALTA_ENVIDO stake from public scores."""
    malas_threshold = target_score // 2
    if my_score < malas_threshold and opp_score < malas_threshold:
        my_pts = calculate_falta_envido_points(my_score, opp_score, target_score, winner=0)
        opp_pts = calculate_falta_envido_points(my_score, opp_score, target_score, winner=1)
        return (
            f"both in malas (< {malas_threshold}) -> winner wins the match immediately "
            f"(You +{my_pts} / Opp +{opp_pts} pts)"
        )
    pts = calculate_falta_envido_points(my_score, opp_score, target_score, winner=0)
    return f"buenas (>= {malas_threshold}) -> {pts} pts"


def _format_hand_summary(summary: HandSummary, viewer: int) -> str:
    mano_lbl = _player_label(summary.mano, viewer)
    winner_lbl = _player_label(summary.winner, viewer)
    my_delta = summary.points_delta_p0 if viewer == 0 else summary.points_delta_p1
    opp_delta = summary.points_delta_p1 if viewer == 0 else summary.points_delta_p0
    my_after = summary.score_after_p0 if viewer == 0 else summary.score_after_p1
    opp_after = summary.score_after_p1 if viewer == 0 else summary.score_after_p0
    return (
        f"- Hand {summary.hand_number} (Mano: {mano_lbl}): "
        f"Envido: {summary.envido_summary} | Truco: {summary.truco_summary} | "
        f"Winner: {winner_lbl} (You +{my_delta}, Opp +{opp_delta}; "
        f"Score: You {my_after} - Opp {opp_after})"
    )


def build_corrective_message(
    reason: str,
    legal_actions: Sequence[Action],
    hand: Sequence[Card] | None = None,
) -> LLMMessage:
    """Build a short corrective user message for retry loops after invalid/illegal output."""
    formatted_actions = ", ".join(_format_action(a, hand) for a in legal_actions)
    content = (
        f"Your previous response was invalid: {reason}\n"
        f"Choose EXACTLY ONE legal action from: [{formatted_actions}].\n"
        'Respond with ONLY a JSON object: {"action": "<EXACT_ACTION_NAME>", "reasoning": "<brief rationale>"}'
    )
    return LLMMessage(role="user", content=content)


class PromptBuilder:
    """Stateless, leak-free serializer from GameState + optional MatchContext to LLM messages."""

    def __init__(self, max_history: int = DEFAULT_MAX_HISTORY) -> None:
        self.max_history = max_history

    def build_messages(
        self,
        state: GameState,
        player: int,
        match_context: MatchContext | None = None,
    ) -> tuple[LLMMessage, ...]:
        if player not in (0, 1):
            raise ValueError(f"Invalid player index {player!r}; expected 0 or 1.")
        if player != state.active_player:
            raise ValueError(
                f"PromptBuilder requires player ({player}) == state.active_player "
                f"({state.active_player}) to prevent out-of-turn hand leakage."
            )

        # CRITICAL: Only ever read state.hands[player]; never access state.hands[1 - player].
        my_hand = state.hands[player]
        my_played = [c for p, c in state.played_cards if p == player]
        opp_played_count = len(state.played_cards) - len(my_played)
        opp_remaining = max(0, 3 - opp_played_count)

        lines: list[str] = []

        # 1. Perspective & Match / Score header
        role_desc = "Mano (acts first in Trick 1)" if state.mano == player else "Pie (acts second in Trick 1)"
        lines.append(f"Role: You are Player {player} — {role_desc}.")

        if match_context is not None:
            my_score = match_context.match_score_p0 if player == 0 else match_context.match_score_p1
            opp_score = match_context.match_score_p1 if player == 0 else match_context.match_score_p0
            target_score = match_context.target_score
            lines.append(
                f"Match: Hand #{match_context.hand_number} | "
                f"Score: You {my_score} - Opponent {opp_score} (target: {target_score})"
            )
            if match_context.history and self.max_history > 0:
                recent = match_context.history[-self.max_history :]
                lines.append(f"Recent hands (last {len(recent)}):")
                for summary in recent:
                    lines.append(_format_hand_summary(summary, player))
        else:
            my_score = state.score_p0 if player == 0 else state.score_p1
            opp_score = state.score_p1 if player == 0 else state.score_p0
            target_score = state.max_score
            lines.append(
                f"Score (this hand): You {my_score} - Opponent {opp_score} (max_score: {target_score})"
            )

        # 2. Player's private cards (no precomputed Envido!)
        lines.append("")
        lines.append("Your remaining hand (current indices for PLAY_CARD_i / PLAY_CARD_DOWN_i):")
        if my_hand:
            for idx, card in enumerate(my_hand):
                lines.append(f"  [{idx}] {card} (Truco rank: {card.truco_rank})")
        else:
            lines.append("  (none)")

        if my_played:
            played_str = ", ".join(f"{c} (Truco rank: {c.truco_rank})" for c in my_played)
            lines.append(f"Your cards already played this hand: {played_str}")

        lines.append(f"Opponent remaining cards in hand: {opp_remaining}")

        # 3. Public table & trick history
        lines.append("")
        lines.append(f"Trick state: Trick {state.current_trick + 1} of 3")
        completed_count = len(state.trick_results)
        if completed_count > 0:
            lines.append("Completed tricks:")
            for t_idx in range(completed_count):
                pair = state.played_cards[t_idx * 2 : t_idx * 2 + 2]
                plays = ", ".join(f"{_player_label(p, player)} played {c}" for p, c in pair)
                outcome = _trick_result_label(state.trick_results[t_idx], player)
                lines.append(f"  Trick {t_idx + 1}: {plays} -> {outcome}")

        if state.trick_cards:
            table_plays = ", ".join(
                f"{_player_label(p, player)} played {c}" for p, c in state.trick_cards
            )
            lines.append(f"Current trick on table: {table_plays}")
        else:
            leader_lbl = _player_label(state.trick_leader, player)
            lines.append(f"Current trick on table: empty ({leader_lbl} leads)")

        # 4. Betting / Call state
        lines.append("")
        if state.pending_envido_response:
            chain_str = " -> ".join(a.name for a in state.envido_chain)
            falta_stake = _format_falta_envido_stake(my_score, opp_score, target_score)
            decline_pts = _envido_decline_points(state.envido_chain)
            pt_word = "pt" if decline_pts == 1 else "pts"
            lines.append(f"Envido: PENDING ENVIDO RESPONSE (chain: {chain_str})")
            if Action.FALTA_ENVIDO in state.envido_chain:
                lines.append(
                    f"  - If accepted (QUIERO_ENVIDO): plays for FALTA_ENVIDO stake ({falta_stake})."
                )
                lines.append(
                    f"  - If declined (NO_QUIERO_ENVIDO): concedes ONLY {decline_pts} {pt_word} "
                    f"to opponent (NOT the Falta stake)."
                )
            else:
                accept_pts = _envido_accept_points(state.envido_chain)
                lines.append(
                    f"  - If accepted (QUIERO_ENVIDO): {accept_pts} pts | "
                    f"If declined (NO_QUIERO_ENVIDO): concedes {decline_pts} {pt_word} to opponent."
                )
                lines.append(
                    f"  - Current FALTA_ENVIDO accepted stake (if raised): {falta_stake}."
                )
        elif state.envido_resolved:
            if state.envido_chain:
                chain_str = " -> ".join(a.name for a in state.envido_chain)
                lines.append(f"Envido: Resolved ({chain_str})")
            else:
                lines.append("Envido: Closed / not called")
        else:
            falta_stake = _format_falta_envido_stake(my_score, opp_score, target_score)
            lines.append("Envido: Open (available in Trick 1)")
            lines.append(f"  - Current FALTA_ENVIDO accepted stake: {falta_stake}.")

        level_desc = _TRUCO_LEVEL_NAMES.get(state.truco_level, f"Level {state.truco_level}")
        if state.pending_truco_response:
            caller_lbl = (
                _player_label(state.truco_caller, player)
                if state.truco_caller is not None
                else "Opponent"
            )
            next_pts = state.truco_level + 1
            lines.append(
                f"Truco: PENDING TRUCO RESPONSE — {caller_lbl} raised to {next_pts} pts "
                f"(current accepted stake: {level_desc})"
            )
        else:
            caller_info = (
                f", last caller: {_player_label(state.truco_caller, player)}"
                if state.truco_caller is not None
                else ""
            )
            lines.append(f"Truco: {level_desc}{caller_info}")

        # 5. Legal actions with exact card-index annotations
        legal_actions = get_legal_actions(state)
        lines.append("")
        lines.append("Legal actions (choose EXACTLY ONE action name):")
        for action in legal_actions:
            lines.append(f"- {_format_action(action, my_hand)}")

        lines.append("")
        lines.append(
            'Respond with ONLY JSON: {"action": "<EXACT_ACTION_NAME>", "reasoning": "<brief rationale>"}'
        )

        return (_SYSTEM_MESSAGE, LLMMessage(role="user", content="\n".join(lines)))
