"""Exact non-pair action values under independent card draws.

The calculation is independent of the simulation engine. It conditions
on the dealer not having a natural after a peek under an ace or
ten-valued upcard. Split is excluded because a finite resplit limit
makes the global multi-hand recursion a different problem. The validator
therefore checks every non-pair initial hand in C1 and every non-pair
hit/stand/double decision in C2 and C3.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from random import Random

from blackjack_rl.experiments.reference import basic_strategy_infinite_s17_policy

CARD_PROBABILITIES = {
    1: 1.0 / 13.0,
    2: 1.0 / 13.0,
    3: 1.0 / 13.0,
    4: 1.0 / 13.0,
    5: 1.0 / 13.0,
    6: 1.0 / 13.0,
    7: 1.0 / 13.0,
    8: 1.0 / 13.0,
    9: 1.0 / 13.0,
    10: 4.0 / 13.0,
}


def add_card(total: int, soft: bool, card: int) -> tuple[int, bool]:
    """Update a Blackjack total represented by total and usable-Ace status."""

    if card == 1:
        if total + 11 <= 21:
            return total + 11, True
        updated = total + 1
        if updated > 21 and soft:
            return updated - 10, False
        return updated, soft
    updated = total + card
    if updated > 21 and soft:
        return updated - 10, False
    return updated, soft


def hand_value(cards: Iterable[int]) -> tuple[int, bool]:
    total = 0
    soft = False
    for card in cards:
        total, soft = add_card(total, soft, card)
    return total, soft


def _conditional_hole_distribution(dealer_upcard: int) -> tuple[tuple[int, float], ...]:
    probabilities = dict(CARD_PROBABILITIES)
    if dealer_upcard == 1:
        probabilities.pop(10)
    elif dealer_upcard == 10:
        probabilities.pop(1)
    normalizer = sum(probabilities.values())
    return tuple(
        (card, probability / normalizer) for card, probability in probabilities.items()
    )


@cache
def _dealer_finish(total: int, soft: bool) -> tuple[tuple[str, float], ...]:
    if total > 21:
        return (("bust", 1.0),)
    if total >= 17:
        return ((str(total), 1.0),)
    outcomes: dict[str, float] = {}
    for card, probability in CARD_PROBABILITIES.items():
        next_total, next_soft = add_card(total, soft, card)
        for outcome, conditional in _dealer_finish(next_total, next_soft):
            outcomes[outcome] = outcomes.get(outcome, 0.0) + probability * conditional
    return tuple(sorted(outcomes.items()))


@cache
def dealer_distribution(dealer_upcard: int) -> tuple[tuple[str, float], ...]:
    """Dealer terminal distribution given no peek-detected natural."""

    outcomes: dict[str, float] = {}
    initial_total, initial_soft = hand_value((dealer_upcard,))
    for hole, probability in _conditional_hole_distribution(dealer_upcard):
        total, soft = add_card(initial_total, initial_soft, hole)
        for outcome, conditional in _dealer_finish(total, soft):
            outcomes[outcome] = outcomes.get(outcome, 0.0) + probability * conditional
    if abs(sum(outcomes.values()) - 1.0) > 1e-12:
        raise ArithmeticError("dealer distribution does not sum to one")
    return tuple(sorted(outcomes.items()))


@cache
def stand_value(total: int, dealer_upcard: int) -> float:
    if total > 21:
        return -1.0
    value = 0.0
    for outcome, probability in dealer_distribution(dealer_upcard):
        if outcome == "bust":
            payoff = 1.0
        else:
            dealer_total = int(outcome)
            payoff = (
                1.0 if total > dealer_total else -1.0 if total < dealer_total else 0.0
            )
        value += probability * payoff
    return value


@cache
def hit_or_stand_value(total: int, soft: bool, dealer_upcard: int) -> float:
    stand = stand_value(total, dealer_upcard)
    hit = 0.0
    for card, probability in CARD_PROBABILITIES.items():
        next_total, next_soft = add_card(total, soft, card)
        continuation = (
            -1.0
            if next_total > 21
            else hit_or_stand_value(next_total, next_soft, dealer_upcard)
        )
        hit += probability * continuation
    return max(stand, hit)


def action_values(
    cards: tuple[int, int],
    dealer_upcard: int,
    *,
    allow_double: bool,
) -> dict[str, float]:
    total, soft = hand_value(cards)
    stand = stand_value(total, dealer_upcard)
    hit = 0.0
    double = 0.0
    for card, probability in CARD_PROBABILITIES.items():
        next_total, next_soft = add_card(total, soft, card)
        hit_continuation = (
            -1.0
            if next_total > 21
            else hit_or_stand_value(next_total, next_soft, dealer_upcard)
        )
        double_continuation = (
            -2.0 if next_total > 21 else 2.0 * stand_value(next_total, dealer_upcard)
        )
        hit += probability * hit_continuation
        double += probability * double_continuation
    values = {"stand": stand, "hit": hit}
    if allow_double:
        values["double"] = double
    return values


def oracle_actions(values: dict[str, float], tolerance: float = 1e-12) -> set[str]:
    maximum = max(values.values())
    return {action for action, value in values.items() if maximum - value <= tolerance}


def _snapshot(
    cards: tuple[int, int], dealer_upcard: int, allow_double: bool
) -> dict[str, object]:
    total, soft = hand_value(cards)
    available = ["hit", "stand"]
    if allow_double:
        available.append("double")
    labels = ["A" if card == 1 else str(card) for card in cards]
    return {
        "round_over": False,
        "dealer_upcard_value": dealer_upcard,
        "dealer_upcard": "A" if dealer_upcard == 1 else str(dealer_upcard),
        "hands": [
            {
                "cards": labels,
                "total": total,
                "soft": soft,
                "bet": 1,
                "split_from_aces": False,
            }
        ],
        "active_index": 0,
        "available_actions": available,
        "insurance_available": False,
    }


@dataclass(frozen=True)
class ReferenceAuditRow:
    condition: str
    card_1: int
    card_2: int
    dealer_upcard: int
    basic_action: str
    oracle_actions: str
    basic_action_value: float
    oracle_value: float
    value_gap: float
    agrees_with_oracle: int


def audit_basic_strategy(tolerance: float = 1e-12) -> list[ReferenceAuditRow]:
    rows: list[ReferenceAuditRow] = []
    rng = Random(0)
    for condition, allow_double in (("C1", False), ("C2_C3_nonpair", True)):
        for first in range(1, 11):
            for second in range(first + 1, 11):
                if {first, second} == {1, 10}:
                    continue
                cards = (first, second)
                for dealer in range(1, 11):
                    values = action_values(cards, dealer, allow_double=allow_double)
                    optimal = oracle_actions(values, tolerance=tolerance)
                    basic = basic_strategy_infinite_s17_policy(
                        _snapshot(cards, dealer, allow_double),
                        rng,
                    )
                    oracle_value = max(values.values())
                    basic_value = values[basic]
                    rows.append(
                        ReferenceAuditRow(
                            condition=condition,
                            card_1=first,
                            card_2=second,
                            dealer_upcard=dealer,
                            basic_action=basic,
                            oracle_actions="|".join(sorted(optimal)),
                            basic_action_value=basic_value,
                            oracle_value=oracle_value,
                            value_gap=oracle_value - basic_value,
                            agrees_with_oracle=int(basic in optimal),
                        )
                    )
    return rows
