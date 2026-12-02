"""Exact infinite-deck values for the first decision of an opening hand.

The Bellman calculation is independent of the simulator's transition
code. It supports C1, C2, and C3 under the formal S17, dealer-peek,
double-after-split, no-resplit-aces, and three-split-limit rules. The
resulting tables benchmark a learned policy's first action only. All
later actions use an exact optimal continuation, so the reported gap is
not whole-policy regret.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.env import snapshot_to_state
from blackjack_rl.experiments.conditions import get_condition

OPENING_ORACLE_ID = "infinite_opening_oracle"
OPENING_TABLE_FORMAT = "blackjack_exact_opening_values"
CONDITION_NAMES = {
    "hit_stand": "C1",
    "hit_stand_double": "C2",
    "hit_stand_double_split": "C3",
}
EXPECTED_STATE_COUNTS = {"C1": 260, "C2": 260, "C3": 330}
DRAW_VALUES = tuple(min(rank, 10) for rank in range(1, 14))
CARD_PROBABILITY = {
    value: Fraction(4 if value == 10 else 1, 13) for value in range(1, 11)
}
DRAW_PROBABILITY = Fraction(1, 13)
ZERO = Fraction(0)
ACTIONS = ("stand", "hit", "double", "split")


def total(low: int, ace_present: bool) -> int:
    """Return a Blackjack total from a low-Ace sum and an Ace indicator."""

    return low + 10 if ace_present and low + 10 <= 21 else low


@dataclass(frozen=True)
class PendingHand:
    low: int
    ace_present: bool
    pair_value: int
    fresh: bool


@dataclass(frozen=True)
class OpeningValues:
    stand: Fraction
    hit: Fraction
    double: Fraction | None
    split: Fraction | None

    def as_dict(self) -> dict[str, Fraction | None]:
        return dict(
            zip(
                ACTIONS,
                (self.stand, self.hit, self.double, self.split),
                strict=True,
            )
        )

    def optimal_actions(self) -> tuple[str, ...]:
        available = {name: value for name, value in self.as_dict().items() if value is not None}
        best = max(available.values())
        return tuple(name for name, value in available.items() if value == best)


class IndependentOpeningOracle:
    """Exact Bellman evaluator for one dealer upcard."""

    def __init__(self, upcard: int):
        if upcard not in range(1, 11):
            raise ValueError("dealer upcard must use Ace=1 or a value from 2 through 10")
        self.upcard = upcard
        self._dealer_finish_cache: dict[tuple[int, bool], tuple[Fraction, ...]] = {}
        self._stand_cache: dict[tuple[int, bool], Fraction] = {}
        self._ordinary_value_cache: dict[PendingHand, Fraction] = {}
        self._pending_value_cache: dict[
            tuple[tuple[PendingHand, ...], int], Fraction
        ] = {}
        self._split_value_cache: dict[
            tuple[int, tuple[PendingHand, ...], int], Fraction
        ] = {}
        self.dealer_distribution = self._dealer_distribution()

    @staticmethod
    def _draw(hand: PendingHand, card: int) -> PendingHand:
        return PendingHand(
            low=hand.low + card,
            ace_present=hand.ace_present or card == 1,
            pair_value=0,
            fresh=False,
        )

    def _dealer_finish(self, low: int, ace_present: bool) -> tuple[Fraction, ...]:
        key = (low, ace_present)
        if key in self._dealer_finish_cache:
            return self._dealer_finish_cache[key]
        shown = total(low, ace_present)
        result: tuple[Fraction, ...]
        if shown > 21:
            result = (Fraction(1),) + (ZERO,) * 5
        elif shown >= 17:
            outcomes = [ZERO] * 6
            outcomes[shown - 16] = Fraction(1)
            result = tuple(outcomes)
        else:
            outcomes = [ZERO] * 6
            for card in DRAW_VALUES:
                for index, probability in enumerate(
                    self._dealer_finish(low + card, ace_present or card == 1)
                ):
                    outcomes[index] += DRAW_PROBABILITY * probability
            result = tuple(outcomes)
        self._dealer_finish_cache[key] = result
        return result

    def _dealer_distribution(self) -> tuple[Fraction, ...]:
        holes = [
            card
            for card in DRAW_VALUES
            if not (self.upcard == 1 and card == 10)
            and not (self.upcard == 10 and card == 1)
        ]
        outcomes = [ZERO] * 6
        for hole in holes:
            for index, probability in enumerate(
                self._dealer_finish(
                    self.upcard + hole,
                    self.upcard == 1 or hole == 1,
                )
            ):
                outcomes[index] += probability / len(holes)
        if sum(outcomes) != 1:
            raise ArithmeticError("dealer distribution does not sum to one")
        return tuple(outcomes)

    def _stand(self, low: int, ace_present: bool) -> Fraction:
        key = (low, ace_present)
        if key in self._stand_cache:
            return self._stand_cache[key]
        player_total = total(low, ace_present)
        if player_total > 21:
            value = Fraction(-1)
        else:
            value = self.dealer_distribution[0]
            for dealer_total in range(17, 22):
                payout = (player_total > dealer_total) - (player_total < dealer_total)
                value += self.dealer_distribution[dealer_total - 16] * payout
        self._stand_cache[key] = value
        return value

    def _ordinary_value(self, hand: PendingHand) -> Fraction:
        if hand in self._ordinary_value_cache:
            return self._ordinary_value_cache[hand]
        if total(hand.low, hand.ace_present) > 21:
            value = Fraction(-1)
        else:
            stand = self._stand(hand.low, hand.ace_present)
            hit = sum(
                (
                    DRAW_PROBABILITY * self._ordinary_value(self._draw(hand, card))
                    for card in DRAW_VALUES
                ),
                ZERO,
            )
            if not hand.fresh:
                value = max(stand, hit)
            else:
                double = 2 * sum(
                    (
                        DRAW_PROBABILITY
                        * self._stand(hand.low + card, hand.ace_present or card == 1)
                        for card in DRAW_VALUES
                    ),
                    ZERO,
                )
                value = max(stand, hit, double)
        self._ordinary_value_cache[hand] = value
        return value

    def _pending_value(
        self,
        hands: tuple[PendingHand, ...],
        splits_left: int,
    ) -> Fraction:
        key = (hands, splits_left)
        if key in self._pending_value_cache:
            return self._pending_value_cache[key]
        if not hands:
            return ZERO
        first, *tail = hands
        rest = tuple(tail)
        without_split = self._ordinary_value(first) + self._pending_value(
            rest,
            splits_left,
        )
        if splits_left == 0 or first.pair_value == 0:
            value = without_split
        else:
            value = max(
                without_split,
                self._split_value(first.pair_value, rest, splits_left),
            )
        self._pending_value_cache[key] = value
        return value

    def _split_value(
        self,
        pair_value: int,
        rest: tuple[PendingHand, ...],
        splits_left: int,
    ) -> Fraction:
        key = (pair_value, rest, splits_left)
        if key in self._split_value_cache:
            return self._split_value_cache[key]
        if splits_left < 1:
            raise ValueError("no split remains")
        if pair_value == 1:
            child = sum(
                (
                    DRAW_PROBABILITY * self._stand(1 + card, True)
                    for card in DRAW_VALUES
                ),
                ZERO,
            )
            value = 2 * child + self._pending_value(rest, splits_left - 1)
        else:
            value = ZERO
            for left in DRAW_VALUES:
                first = PendingHand(
                    low=pair_value + left,
                    ace_present=left == 1,
                    pair_value=pair_value if left == pair_value else 0,
                    fresh=True,
                )
                for right in DRAW_VALUES:
                    second = PendingHand(
                        low=pair_value + right,
                        ace_present=right == 1,
                        pair_value=pair_value if right == pair_value else 0,
                        fresh=True,
                    )
                    value += (
                        DRAW_PROBABILITY
                        * DRAW_PROBABILITY
                        * self._pending_value(
                            (first, second) + rest,
                            splits_left - 1,
                        )
                    )
        self._split_value_cache[key] = value
        return value

    def opening(self, first: int, second: int, condition: str) -> OpeningValues:
        if (
            first not in range(1, 11)
            or second not in range(1, 11)
            or {first, second} == {1, 10}
        ):
            raise ValueError("two non-natural opening card values are required")
        if condition not in EXPECTED_STATE_COUNTS:
            raise ValueError("condition must be C1, C2, or C3")
        pair_value = first if first == second else 0
        hand = PendingHand(
            low=first + second,
            ace_present=first == 1 or second == 1,
            pair_value=pair_value,
            fresh=True,
        )
        stand = self._stand(hand.low, hand.ace_present)
        hit = sum(
            (
                DRAW_PROBABILITY * self._ordinary_value(self._draw(hand, card))
                for card in DRAW_VALUES
            ),
            ZERO,
        )
        double: Fraction | None = None
        split: Fraction | None = None
        if condition != "C1":
            double = 2 * sum(
                (
                    DRAW_PROBABILITY
                    * self._stand(hand.low + card, hand.ace_present or card == 1)
                    for card in DRAW_VALUES
                ),
                ZERO,
            )
        if condition == "C3" and pair_value:
            split = self._split_value(pair_value, (), 3)
        return OpeningValues(stand, hit, double, split)


def _peek_survival_probability(upcard: int) -> Fraction:
    if upcard == 1:
        return Fraction(9, 13)
    if upcard == 10:
        return Fraction(12, 13)
    return Fraction(1)


def opening_snapshot(
    first: int,
    second: int,
    upcard: int,
    condition_name: str,
) -> dict[str, Any]:
    """Build a nonterminal simulator snapshot for querying a fitted policy."""

    safe_hole = 7 if upcard in (1, 10) else 10
    engine = BlackjackEngine(rules=get_condition(condition_name).rules, seed=541)
    snapshot = engine.new_round(
        1,
        player_cards=[first, second],
        dealer_cards=[upcard, safe_hole],
    )
    if bool(snapshot["round_over"]):
        raise RuntimeError("opening benchmark state unexpectedly ended the round")
    return snapshot  # type: ignore[return-value]


def generate_opening_oracle_tables() -> dict[str, list[dict[str, Any]]]:
    """Generate canonical exact tables for all three action settings."""

    grouped: dict[tuple[str, tuple[int, ...]], list[dict[str, Any]]] = {}
    for upcard in range(1, 11):
        oracle = IndependentOpeningOracle(upcard)
        for first in range(1, 11):
            for second in range(first, 11):
                if (first, second) == (1, 10):
                    continue
                deal_mass = (
                    (2 if first != second else 1)
                    * CARD_PROBABILITY[first]
                    * CARD_PROBABILITY[second]
                    * CARD_PROBABILITY[upcard]
                    * _peek_survival_probability(upcard)
                )
                for condition_name, condition_short in CONDITION_NAMES.items():
                    values = oracle.opening(first, second, condition_short)
                    value_map = values.as_dict()
                    available = tuple(
                        action for action in ACTIONS if value_map[action] is not None
                    )
                    snapshot = opening_snapshot(
                        first,
                        second,
                        upcard,
                        condition_name,
                    )
                    if set(available) != set(snapshot["available_actions"]):
                        raise RuntimeError(
                            "opening oracle and simulator disagree about legal actions"
                        )
                    state = snapshot_to_state(snapshot)
                    key = (condition_short, state)
                    grouped.setdefault(key, []).append(
                        {
                            "first": first,
                            "second": second,
                            "upcard": upcard,
                            "pair": first == second,
                            "deal_mass": deal_mass,
                            "legal_actions": available,
                            "optimal_actions": values.optimal_actions(),
                            "values": value_map,
                        }
                    )

    output: dict[str, list[dict[str, Any]]] = {
        condition: [] for condition in EXPECTED_STATE_COUNTS
    }
    for (condition, state), rows in sorted(grouped.items()):
        control = rows[0]
        identity = ("legal_actions", "optimal_actions", "values")
        if any(
            any(row[field] != control[field] for field in identity)
            for row in rows[1:]
        ):
            raise RuntimeError("one encoded opening state aliases different exact values")
        deal_mass = sum((row["deal_mass"] for row in rows), ZERO)
        pair_mass = sum(
            (row["deal_mass"] for row in rows if row["pair"]),
            ZERO,
        )
        output[condition].append(
            {
                "condition": condition,
                "encoded_state": list(state),
                "representative_player_card_1": control["first"],
                "representative_player_card_2": control["second"],
                "dealer_upcard": control["upcard"],
                "card_value_combinations": len(rows),
                "pair_origin": (
                    "pair_only"
                    if pair_mass == deal_mass
                    else "nonpair_only"
                    if pair_mass == 0
                    else "mixed"
                ),
                "initial_deal_probability_fraction": str(deal_mass),
                "legal_actions": list(control["legal_actions"]),
                "optimal_actions": list(control["optimal_actions"]),
                **{
                    f"value_{action}_fraction": (
                        str(control["values"][action])
                        if control["values"][action] is not None
                        else None
                    )
                    for action in ACTIONS
                },
            }
        )
    observed = {name: len(rows) for name, rows in output.items()}
    if observed != EXPECTED_STATE_COUNTS:
        raise RuntimeError(
            f"canonical opening-state counts changed: {observed!r}"
        )
    return output


def _strict_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")


def opening_oracle_payloads() -> dict[str, bytes]:
    """Return the canonical serialized table for each action setting."""

    payloads: dict[str, bytes] = {}
    for condition, rows in generate_opening_oracle_tables().items():
        payload = {
            "record_format": OPENING_TABLE_FORMAT,
            "oracle_id": OPENING_ORACLE_ID,
            "condition": condition,
            "state_count": len(rows),
            "rows": rows,
        }
        payloads[f"exact_openings_{condition.lower()}.json"] = _strict_json_bytes(
            payload
        )
    return payloads


def write_opening_oracle_tables(
    directory: Path,
    *,
    payloads: dict[str, bytes] | None = None,
) -> dict[str, str]:
    """Write deterministic protocol tables and return their SHA-256 hashes."""

    directory.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for filename, data in (payloads or opening_oracle_payloads()).items():
        path = directory / filename
        temporary = path.with_name(f".{path.name}.pending-{os.getpid()}")
        temporary.write_bytes(data)
        os.replace(temporary, path)
        hashes[filename] = hashlib.sha256(data).hexdigest()
    return hashes


def read_opening_oracle_table(path: Path, condition: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("record_format") != OPENING_TABLE_FORMAT:
        raise ValueError("unsupported opening-oracle format")
    if payload.get("oracle_id") != OPENING_ORACLE_ID:
        raise ValueError("opening-oracle identifier mismatch")
    if payload.get("condition") != condition:
        raise ValueError("opening-oracle condition mismatch")
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != EXPECTED_STATE_COUNTS[condition]:
        raise ValueError("opening-oracle table is incomplete")
    return rows
