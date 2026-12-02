from __future__ import annotations

import unittest

from blackjack_rl.validation.oracle import (
    action_values,
    add_card,
    dealer_distribution,
    hand_value,
    oracle_actions,
)


class ExactOracleTests(unittest.TestCase):
    def test_ace_after_soft_twenty_one_becomes_hard_twelve(self) -> None:
        self.assertEqual(add_card(21, True, 1), (12, False))
        for cards in ((1, 10, 1), (10, 1, 1), (1, 1, 10)):
            self.assertEqual(hand_value(cards), (12, False))

    def test_dealer_distributions_sum_to_one(self) -> None:
        for upcard in range(1, 11):
            self.assertAlmostEqual(
                sum(probability for _, probability in dealer_distribution(upcard)),
                1.0,
            )

    def test_clear_hit_and_stand_cases(self) -> None:
        self.assertIn(
            "stand",
            oracle_actions(action_values((10, 10), 6, allow_double=True)),
        )
        self.assertIn(
            "hit",
            oracle_actions(action_values((5, 6), 10, allow_double=False)),
        )

    def test_clear_double_case(self) -> None:
        self.assertIn(
            "double",
            oracle_actions(action_values((5, 6), 6, allow_double=True)),
        )


if __name__ == "__main__":
    unittest.main()
