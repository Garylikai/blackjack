"""Randomized simulator invariant audit across formal decks and conditions."""

from __future__ import annotations

import argparse
from random import Random

import numpy as np

from blackjack_rl.engine.finite_shoe import FiniteDeckEngine
from blackjack_rl.env import ID_TO_ACTION, action_mask_from_snapshot
from blackjack_rl.experiments.conditions import DECKS, PRIMARY_CONDITIONS, deck_config
from blackjack_rl.experiments.seeding import derive_seed


def audit(rounds: int, seed: int) -> None:
    if rounds <= 0:
        raise ValueError("rounds must be positive")
    for deck in DECKS:
        engine_cls, engine_kwargs = deck_config(deck)
        for condition_name, condition in PRIMARY_CONDITIONS.items():
            engine = engine_cls(
                rules=condition.rules,
                seed=derive_seed(seed, f"audit_cards_{deck}_{condition_name}"),
                **engine_kwargs,
            )
            chooser = Random(
                derive_seed(seed, f"audit_actions_{deck}_{condition_name}")
            )
            decisions = 0
            for _ in range(rounds):
                snapshot = engine.new_round(1)
                while not bool(snapshot["round_over"]):
                    mask = action_mask_from_snapshot(snapshot)
                    legal = [int(value) for value in np.flatnonzero(mask)]
                    if not legal:
                        raise AssertionError("live state has no legal action")
                    action = chooser.choice(legal)
                    snapshot = engine.step(ID_TO_ACTION[action])
                    decisions += 1
                if isinstance(engine, FiniteDeckEngine):
                    # After settlement every dealt card, including the hole card, is public.
                    # A complete shoe has Hi-Lo sum zero.
                    expected_count = -sum(engine.hilo_value(card) for card in engine._shoe)
                    if snapshot["running_count"] != expected_count:
                        raise AssertionError("public count disagrees with shoe conservation")
                    if snapshot["cards_remaining"] + snapshot["cards_dealt"] != 52 * engine.num_decks:
                        raise AssertionError("finite-shoe card counts do not sum")
                result = snapshot["result"]
                if result is None:
                    raise AssertionError("terminal state has no result")
                if not all(hand["finished"] for hand in snapshot["hands"]):
                    raise AssertionError("terminal round contains an unfinished hand")
                if result["player_hands"] != snapshot["hands"]:
                    raise AssertionError("terminal result hand records disagree with the settled hands")
                if (
                    abs(
                        sum(result["hand_payouts"])
                        + result["insurance_payout"]
                        - result["total_payout"]
                    )
                    > 1e-12
                ):
                    raise AssertionError("payout components do not sum")
            print(
                f"passed deck={deck} condition={condition_name} "
                f"rounds={rounds} decisions={decisions}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    audit(args.rounds, args.seed)


if __name__ == "__main__":
    main()
