import unittest
from collections import Counter

from blackjack_rl.engine.base import Rules
from blackjack_rl.engine.finite_shoe import FiniteDeckEngine


class TestFiniteDeckEngine(unittest.TestCase):
    def test_one_deck_has_52_cards(self):
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0)
        self.assertEqual(engine.cards_remaining(), 52)

    def test_six_decks_have_312_cards(self):
        engine = FiniteDeckEngine(num_decks=6, penetration=1.0)
        self.assertEqual(engine.cards_remaining(), 312)

    def test_draw_rank_decreases_cards_remaining(self):
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0)
        before = engine.cards_remaining()
        engine.draw_rank()
        after = engine.cards_remaining()
        self.assertEqual(after, before - 1)

    def test_one_deck_contains_exactly_four_of_each_rank(self):
        engine = FiniteDeckEngine(num_decks=1, penetration=1.0, seed=1)

        drawn = [engine.draw_rank() for _ in range(52)]
        counts = Counter(drawn)

        self.assertEqual(len(drawn), 52)
        for rank in range(1, 14):
            self.assertEqual(counts[rank], 4)

    def test_six_decks_contain_exactly_twenty_four_of_each_rank(self):
        engine = FiniteDeckEngine(num_decks=6, penetration=1.0, seed=1)

        drawn = [engine.draw_rank() for _ in range(312)]
        counts = Counter(drawn)

        for rank in range(1, 14):
            self.assertEqual(counts[rank], 24)

    def test_new_round_consumes_four_initial_cards(self):
        engine = FiniteDeckEngine(
            num_decks=1,
            penetration=1.0,
            rules=Rules(allow_insurance=False),
            seed=1,
        )

        before = engine.cards_remaining()
        engine.new_round(bet=1)
        after = engine.cards_remaining()

        self.assertEqual(after, before - 4)

    def test_needs_reshuffle_after_penetration_reached(self):
        engine = FiniteDeckEngine(num_decks=1, penetration=0.5, seed=1)

        for _ in range(26):
            engine.draw_rank()

        self.assertTrue(engine.needs_reshuffle())

    def test_new_round_reshuffles_when_penetration_reached(self):
        engine = FiniteDeckEngine(
            num_decks=1,
            penetration=0.5,
            rules=Rules(allow_insurance=False),
            seed=1,
        )

        for _ in range(26):
            engine.draw_rank()

        self.assertTrue(engine.needs_reshuffle())

        engine.new_round(bet=1)

        # Reshuffle to 52 cards.
        # The initial deal then uses four cards.
        self.assertEqual(engine.cards_remaining(), 48)

    def test_invalid_num_decks_too_low(self):
        with self.assertRaises(ValueError):
            FiniteDeckEngine(num_decks=0)

    def test_invalid_num_decks_too_high(self):
        with self.assertRaises(ValueError):
            FiniteDeckEngine(num_decks=9)

    def test_invalid_penetration_zero(self):
        with self.assertRaises(ValueError):
            FiniteDeckEngine(num_decks=1, penetration=0)

    def test_invalid_penetration_above_one(self):
        with self.assertRaises(ValueError):
            FiniteDeckEngine(num_decks=1, penetration=1.1)


if __name__ == "__main__":
    unittest.main()
