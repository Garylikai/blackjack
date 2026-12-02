from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from blackjack_rl.engine.base import Hand, Rules


def can_surrender(hand: Hand, rules: Rules) -> bool:
    if not rules.allow_surrender:
        return False
    if not rules.late_surrender:
        return False
    if hand.finished or hand.surrendered or hand.busted:
        return False
    if hand.is_split_hand:
        return False
    if len(hand.cards) != 2:
        return False
    if hand.took_action:
        return False
    return True


def apply_surrender(hand: Hand) -> None:
    hand.surrendered = True
    hand.finished = True
    hand.took_action = True
