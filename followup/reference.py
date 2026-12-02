"""Independent opening checks and comparison to the six-deck S17 chart."""

import ast
import csv
from collections import Counter
from itertools import combinations_with_replacement
from random import Random

from blackjack_rl.experiments.conditions import deck_config, get_condition
from blackjack_rl.experiments.reference import (
    basic_strategy_6deck_s17_policy,
    basic_strategy_infinite_s17_policy,
)
from blackjack_rl.validation.opening_oracle import opening_snapshot

from .design import CONDITIONS


def six_deck_chart(x, y, up, condition="C3"):
    """Apply the published six-deck opening chart and the study's restricted-action rules."""
    if condition not in CONDITIONS:
        raise ValueError("unrecognized action setting")

    def double_or(fallback):
        return "double" if condition != "C1" else fallback

    dealer = 11 if up == 1 else up
    if x == y and condition == "C3":
        if x in (1, 8) or dealer in {
            2: range(2, 8),
            3: range(2, 8),
            4: (5, 6),
            6: range(2, 7),
            7: range(2, 8),
            9: (2, 3, 4, 5, 6, 8, 9),
        }.get(x, ()):
            return "split"
    if 1 in (x, y):
        other = y if x == 1 else x
        if dealer in {
            2: (5, 6),
            3: (5, 6),
            4: (4, 5, 6),
            5: (4, 5, 6),
            6: (3, 4, 5, 6),
            7: (3, 4, 5, 6),
        }.get(other, ()):
            return double_or("stand" if other == 7 else "hit")
        return "stand" if other >= 8 or (other == 7 and dealer in (2, 7, 8)) else "hit"
    total = x + y
    if dealer in {9: range(3, 7), 10: range(2, 10), 11: range(2, 11)}.get(total, ()):
        return double_or("hit")
    return (
        "stand"
        if (
            total >= 17
            or (total == 12 and 4 <= dealer <= 6)
            or (13 <= total <= 16 and 2 <= dealer <= 6)
        )
        else "hit"
    )


def check_reference_settings():
    # These are the simulator rules. A two-card chart cannot verify the dealing process.
    common = dict(
        dealer_hits_soft_17=False,
        blackjack_payout=1.5,
        peek_for_blackjack=True,
        allow_double_after_split=True,
        allow_surrender=False,
        allow_insurance=False,
        max_splits=3,
        resplit_aces=False,
        hit_split_aces=False,
        split_on_same_value=True,
    )
    for label, name in CONDITIONS.items():
        rules = get_condition(name).rules
        expected = {
            **common,
            "allow_double": label != "C1",
            "allow_split": label == "C3",
        }
        if any(getattr(rules, k) != v for k, v in expected.items()):
            raise ValueError(
                f"the opening reference does not match the configured rules in {label}"
            )
    if deck_config("finite_6deck")[1] != {"num_decks": 6, "penetration": 0.75}:
        raise ValueError("unexpected six-deck dealing settings")


def reference_rows(opening_csv):
    check_reference_settings()
    rng = Random(0)
    seen = set()
    counts: Counter[str] = Counter()
    with open(opening_csv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            # The same oracle is copied for every algorithm and seed. Audit each observation once.
            if row["agent"] != "dqn" or int(row["seed"]) != 1001:
                continue
            cond = row["oracle_condition"]
            key = cond, row["encoded_state"]
            if key in seen:
                raise ValueError("duplicate exact opening")
            seen.add(key)
            x, y, up = (
                int(row[f])
                for f in (
                    "representative_player_card_1",
                    "representative_player_card_2",
                    "dealer_upcard",
                )
            )
            action = basic_strategy_infinite_s17_policy(
                opening_snapshot(x, y, up, CONDITIONS[cond]), rng
            )
            choices = ast.literal_eval(row["optimal_actions"])
            counts[cond] += 1
            yield dict(
                deck="infinite",
                condition=cond,
                player_first=x,
                player_second=y,
                dealer=up,
                action=action,
                reference_actions="|".join(choices),
                evidence="exact_opening_oracle",
                match=action in choices,
            )
    if counts != {"C1": 260, "C2": 260, "C3": 330}:
        raise ValueError("incomplete independent-draw reference audit")
    for condition in CONDITIONS:
        evidence = "six_deck_chart" if condition == "C3" else "restricted_chart"
        for x, y in combinations_with_replacement(range(1, 11), 2):
            if (x, y) == (1, 10):
                continue
            for up in range(1, 11):
                snap = opening_snapshot(x, y, up, CONDITIONS[condition])
                action = basic_strategy_6deck_s17_policy(snap, rng)
                expected = six_deck_chart(x, y, up, condition)
                yield dict(
                    deck="finite_6deck",
                    condition=condition,
                    player_first=x,
                    player_second=y,
                    dealer=up,
                    action=action,
                    reference_actions=expected,
                    evidence=evidence,
                    match=action == expected,
                )
