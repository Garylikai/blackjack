from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blackjack_rl.engine.base import BlackjackEngine


def can_offer_insurance(engine: BlackjackEngine) -> bool:
    if not engine.rules.allow_insurance:
        return False
    if engine.state.round_over:
        return False
    if engine.state.insurance_taken:
        return False
    if len(engine.state.hands) != 1:
        return False
    hand = engine.state.hands[0]
    if hand.took_action:
        return False
    if engine.dealer_upcard_value() != 1:
        return False
    return True


def place_insurance(engine: BlackjackEngine, take: bool) -> None:
    if not can_offer_insurance(engine):
        raise ValueError("insurance is not available")
    engine.state.insurance_taken = True
    engine.state.insurance_bet = 0.5 * engine.state.hands[0].bet if take else 0.0


def resolve_insurance(engine: BlackjackEngine) -> float:
    if engine.state.insurance_resolved:
        return 0.0
    engine.state.insurance_resolved = True
    if engine.state.insurance_bet <= 0:
        return 0.0
    if engine.is_blackjack(engine.state.dealer_cards):
        return 2.0 * engine.state.insurance_bet
    return -engine.state.insurance_bet
