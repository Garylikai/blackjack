"""Threshold and dealing-model-specific basic-strategy reference policies.

S17 means the dealer stands on soft 17. DAS means double after split is
allowed. The random legal reference is implemented by
RandomLegalPolicyAdapter in the evaluation module, so reference actions
have one shared implementation.
"""

from __future__ import annotations

from collections.abc import Callable
from random import Random
from typing import Any, cast

from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine

Snapshot = dict[str, Any]
PolicyFn = Callable[[Snapshot, Random], str]


def dealer_upcard_for_strategy(snap: Snapshot) -> int:
    """Return dealer upcard as 2-11, with Ace represented as 11."""
    value = int(snap["dealer_upcard_value"])
    return 11 if value == 1 else value


def card_label_value(label: object) -> int:
    text = str(label)

    if text == "A":
        return 11

    if text in {"J", "Q", "K"}:
        return 10

    return int(text)


def active_hand(snap: Snapshot) -> Snapshot:
    return cast(Snapshot, snap["hands"][snap["active_index"]])


def legal_set(snap: Snapshot) -> set[str]:
    if bool(snap["insurance_available"]):
        return {"no_insurance", "take_insurance"}

    return set(str(action) for action in snap["available_actions"])


def choose_with_fallback(legal: set[str], choices: list[str]) -> str:
    for action in choices:
        if action in legal:
            return action

    # Choose a legal fallback if none of the preferred actions is available.
    if "stand" in legal:
        return "stand"
    if "hit" in legal:
        return "hit"

    return sorted(legal)[0]


def threshold_17_policy(snap: Snapshot, rng: Random) -> str:
    if bool(snap["insurance_available"]):
        return "no_insurance"

    hand = active_hand(snap)
    total = int(hand["total"])
    legal = legal_set(snap)

    if total >= 17:
        return choose_with_fallback(legal, ["stand", "hit"])

    return choose_with_fallback(legal, ["hit", "stand"])


def _basic_strategy_s17_policy(
    snap: Snapshot,
    rng: Random,
    *,
    infinite_deck: bool,
) -> str:
    """Condition-matched S17/DAS basic strategy with legal-action fallback."""
    if bool(snap["insurance_available"]):
        return "no_insurance"

    hand = active_hand(snap)
    legal = legal_set(snap)

    total = int(hand["total"])
    soft = bool(hand["soft"])
    dealer = dealer_upcard_for_strategy(snap)
    cards = list(hand["cards"])

    # Late surrender, simplified multi-deck S17 rule.
    # Treat this before hard-total play but after checking that surrender is legal.
    if "surrender" in legal and not soft:
        if total == 16 and dealer in {9, 10, 11}:
            # Many tables split 8,8 rather than surrender, so let pair strategy handle it.
            values = [card_label_value(card) for card in cards]
            if not (
                len(values) == 2 and values[0] == values[1] == 8 and "split" in legal
            ):
                return "surrender"
        if total == 15 and dealer == 10:
            return "surrender"

    # Pair splitting.
    if "split" in legal and len(cards) == 2:
        values = [card_label_value(card) for card in cards]
        pair_value = values[0] if values[0] == values[1] else None

        if pair_value is not None:
            if pair_value in {11, 8}:  # A,A and 8,8
                return "split"
            if pair_value == 10:
                pass
            elif pair_value == 9:
                if dealer in {2, 3, 4, 5, 6, 8, 9}:
                    return "split"
            elif pair_value == 7:
                if dealer in {2, 3, 4, 5, 6, 7}:
                    return "split"
            elif pair_value == 6:
                if dealer in {2, 3, 4, 5, 6}:
                    return "split"
            elif pair_value == 5:
                pass
            elif pair_value == 4:
                if dealer in {5, 6}:
                    return "split"
            elif pair_value in {2, 3}:
                if dealer in {2, 3, 4, 5, 6, 7}:
                    return "split"

    # Soft totals.
    if soft:
        if total >= 20:
            return choose_with_fallback(legal, ["stand", "hit"])

        if total == 19:
            # Multi-deck S17: soft 19 stands against every dealer upcard.
            return choose_with_fallback(legal, ["stand", "hit"])

        if total == 18:
            if dealer in {3, 4, 5, 6}:
                return choose_with_fallback(legal, ["double", "stand", "hit"])
            if dealer in {2, 7, 8}:
                return choose_with_fallback(legal, ["stand", "hit"])
            return choose_with_fallback(legal, ["hit", "stand"])

        if total == 17:
            if dealer in {3, 4, 5, 6}:
                return choose_with_fallback(legal, ["double", "hit", "stand"])
            return choose_with_fallback(legal, ["hit", "stand"])

        if total == 16:
            if dealer in {4, 5, 6}:
                return choose_with_fallback(legal, ["double", "hit", "stand"])
            return choose_with_fallback(legal, ["hit", "stand"])

        if total == 15:
            double_upcards = {5, 6} if infinite_deck else {4, 5, 6}
            if dealer in double_upcards:
                return choose_with_fallback(legal, ["double", "hit", "stand"])
            return choose_with_fallback(legal, ["hit", "stand"])

        if total == 14:
            if dealer in {5, 6}:
                return choose_with_fallback(legal, ["double", "hit", "stand"])
            return choose_with_fallback(legal, ["hit", "stand"])

        if total == 13:
            double_upcards = {6} if infinite_deck else {5, 6}
            if dealer in double_upcards:
                return choose_with_fallback(legal, ["double", "hit", "stand"])
            return choose_with_fallback(legal, ["hit", "stand"])

        return choose_with_fallback(legal, ["hit", "stand"])

    # Hard totals.
    if total >= 17:
        return choose_with_fallback(legal, ["stand", "hit"])

    if 13 <= total <= 16:
        if dealer in {2, 3, 4, 5, 6}:
            return choose_with_fallback(legal, ["stand", "hit"])
        return choose_with_fallback(legal, ["hit", "stand"])

    if total == 12:
        if dealer in {4, 5, 6}:
            return choose_with_fallback(legal, ["stand", "hit"])
        return choose_with_fallback(legal, ["hit", "stand"])

    if total == 11:
        if dealer == 11:
            return choose_with_fallback(legal, ["hit", "stand"])
        return choose_with_fallback(legal, ["double", "hit", "stand"])

    if total == 10:
        if dealer in {2, 3, 4, 5, 6, 7, 8, 9}:
            return choose_with_fallback(legal, ["double", "hit", "stand"])
        return choose_with_fallback(legal, ["hit", "stand"])

    if total == 9:
        if dealer in {3, 4, 5, 6}:
            return choose_with_fallback(legal, ["double", "hit", "stand"])
        return choose_with_fallback(legal, ["hit", "stand"])

    return choose_with_fallback(legal, ["hit", "stand"])


def basic_strategy_6deck_s17_policy(snap: Snapshot, rng: Random) -> str:
    return _basic_strategy_s17_policy(
        snap,
        rng,
        infinite_deck=False,
    )


def basic_strategy_infinite_s17_policy(snap: Snapshot, rng: Random) -> str:
    return _basic_strategy_s17_policy(
        snap,
        rng,
        infinite_deck=True,
    )


def basic_strategy_policy_for_deck(deck: str) -> PolicyFn:
    if deck == "infinite":
        return basic_strategy_infinite_s17_policy
    if deck == "finite_6deck":
        return basic_strategy_6deck_s17_policy
    raise ValueError(f"unknown deck setting: {deck}")


def basic_strategy_policy_for_engine(
    engine_cls: type[BlackjackEngine],
) -> PolicyFn:
    if issubclass(engine_cls, FiniteDeckEngine):
        return basic_strategy_6deck_s17_policy
    return basic_strategy_infinite_s17_policy
