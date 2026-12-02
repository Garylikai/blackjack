from __future__ import annotations

import unittest
from random import Random

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.experiments.reference import (
    basic_strategy_6deck_s17_policy,
    basic_strategy_infinite_s17_policy,
)


class DeckMatchedBasicStrategyTests(unittest.TestCase):
    def _snapshot(self, player_cards, dealer_cards):
        engine = BlackjackEngine(
            rules=Rules(
                allow_double=True,
                allow_split=False,
                allow_surrender=False,
                allow_insurance=False,
            ),
            seed=1,
        )
        return engine.new_round(
            1,
            player_cards=player_cards,
            dealer_cards=dealer_cards,
        )

    def test_infinite_soft_13_vs_5_hits_while_six_deck_doubles(self):
        snapshot = self._snapshot([1, 2], [5, 10])
        rng = Random(1)
        self.assertEqual(
            basic_strategy_infinite_s17_policy(snapshot, rng),
            "hit",
        )
        self.assertEqual(
            basic_strategy_6deck_s17_policy(snapshot, rng),
            "double",
        )

    def test_infinite_soft_15_vs_4_hits_while_six_deck_doubles(self):
        snapshot = self._snapshot([1, 4], [4, 10])
        rng = Random(1)
        self.assertEqual(
            basic_strategy_infinite_s17_policy(snapshot, rng),
            "hit",
        )
        self.assertEqual(
            basic_strategy_6deck_s17_policy(snapshot, rng),
            "double",
        )


if __name__ == "__main__":
    unittest.main()
