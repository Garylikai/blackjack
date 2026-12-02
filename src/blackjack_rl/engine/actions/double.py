from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blackjack_rl.engine.base import BlackjackEngine, Hand, Rules


def can_double(hand: Hand, rules: Rules) -> bool:
    if not rules.allow_double:
        return False
    if hand.finished or hand.surrendered or hand.busted:
        return False
    if len(hand.cards) != 2:
        return False
    if hand.took_action:
        return False
    if hand.is_split_hand and not rules.allow_double_after_split:
        return False
    if hand.split_from_aces and not rules.hit_split_aces:
        return False
    return True


def apply_double(engine: BlackjackEngine, hand: Hand) -> None:
    if not can_double(hand, engine.rules):
        raise ValueError("double is not allowed")
    hand.bet *= 2
    hand.doubled = True
    hand.took_action = True
    hand.cards.append(engine.draw_rank())
    if engine.is_bust(hand.cards):
        hand.busted = True
    else:
        hand.stood = True
    hand.finished = True
