"""Engine tests. From the repository root, run:

python -m pytest -q tests/test_blackjack_engine.py
"""

import unittest

from blackjack_rl.engine.base import BlackjackEngine, Rules


class ScriptedEngine(BlackjackEngine):
    """Deterministic engine: cards are dealt from the given list in order.

    new_round draws in this order:
        player card 1, player card 2, dealer upcard, dealer hole card
    Later hits/doubles/dealer hits consume the remaining cards in order.
    """

    def __init__(self, cards, rules=None):
        super().__init__(rules=rules or Rules())
        self.cards = list(cards)

    def draw_rank(self):
        if not self.cards:
            raise RuntimeError("ScriptedEngine ran out of cards.")
        return self.cards.pop(0)


def new_scripted_round(cards, actions=(), rules=None, bet=1, insurance=None):
    engine = ScriptedEngine(cards, rules=rules)
    snap = engine.new_round(bet=bet)

    if insurance is not None and snap["insurance_available"]:
        snap = engine.take_insurance(insurance)

    for action in actions:
        snap = engine.snapshot()
        if snap["round_over"]:
            break
        engine.step(action)

    return engine.snapshot()


class TestBlackjackEngine(unittest.TestCase):
    def test_inactive_extensions_are_disabled_by_default(self):
        rules = Rules()
        self.assertFalse(rules.allow_insurance)
        self.assertFalse(rules.allow_surrender)
        self.assertFalse(rules.late_surrender)
        snap = new_scripted_round([9, 7, 1, 13])
        self.assertTrue(snap["round_over"])
        self.assertFalse(snap["insurance_available"])
        self.assertEqual(snap["result"]["total_payout"], -1.0)

    def test_surrender_requires_both_explicit_rule_flags(self):
        snap = new_scripted_round([10, 6, 9, 7], rules=Rules(allow_surrender=True))
        self.assertNotIn("surrender", snap["available_actions"])

    # Initial action availability.
    def test_initial_two_card_actions_include_double_and_surrender(self):
        snap = new_scripted_round([5, 6, 9, 7], rules=Rules(allow_surrender=True, late_surrender=True))
        self.assertFalse(snap["round_over"])
        self.assertEqual(
            set(snap["available_actions"]), {"hit", "stand", "double", "surrender"}
        )

    def test_pair_allows_split(self):
        snap = new_scripted_round([8, 8, 6, 10], rules=Rules(allow_surrender=True, late_surrender=True))
        self.assertEqual(
            set(snap["available_actions"]),
            {"hit", "stand", "double", "split", "surrender"},
        )

    def test_same_value_ten_jack_allows_split_by_default(self):
        snap = new_scripted_round([10, 11, 6, 10])
        self.assertIn("split", snap["available_actions"])

    def test_after_hit_only_hit_or_stand_remain(self):
        snap = new_scripted_round([5, 6, 9, 7, 2], actions=["hit"])
        self.assertEqual(set(snap["available_actions"]), {"hit", "stand"})

    def test_split_aces_cannot_hit_by_default(self):
        # A,A vs 6,10; splitting draws 2 and 3 onto the two aces.
        snap = new_scripted_round([1, 1, 6, 10, 2, 3, 10], actions=["split"])
        self.assertTrue(snap["round_over"])
        self.assertEqual(len(snap["hands"]), 2)
        self.assertTrue(all(hand["finished"] for hand in snap["hands"]))

    # Blackjack / insurance.
    def test_player_blackjack_pays_three_to_two(self):
        snap = new_scripted_round([1, 13, 9, 7])
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["outcome_labels"], ["blackjack"])
        self.assertEqual(snap["result"]["total_payout"], 1.5)

    def test_dealer_blackjack_with_ten_upcard_auto_resolves(self):
        snap = new_scripted_round([9, 7, 13, 1])
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["outcome_labels"], ["dealer_blackjack"])
        self.assertEqual(snap["result"]["total_payout"], -1.0)

    def test_dealer_ace_upcard_blackjack_waits_for_insurance_decision(self):
        snap = new_scripted_round([9, 7, 1, 13], rules=Rules(allow_insurance=True))
        self.assertFalse(snap["round_over"])
        self.assertTrue(snap["insurance_available"])
        self.assertEqual(snap["available_actions"], [])

    def test_insurance_taken_against_dealer_blackjack_breaks_even(self):
        snap = new_scripted_round([9, 7, 1, 13], insurance=True, rules=Rules(allow_insurance=True))
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["hand_payouts"], [-1])
        self.assertEqual(snap["result"]["insurance_payout"], 1.0)
        self.assertEqual(snap["result"]["total_payout"], 0.0)

    def test_insurance_declined_against_dealer_blackjack_loses_main_bet(self):
        snap = new_scripted_round([9, 7, 1, 13], insurance=False, rules=Rules(allow_insurance=True))
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["total_payout"], -1.0)

    def test_player_blackjack_vs_dealer_ace_non_blackjack_after_insurance_decision(
        self,
    ):
        snap = new_scripted_round([1, 13, 1, 9], insurance=False, rules=Rules(allow_insurance=True))
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["outcome_labels"], ["blackjack"])
        self.assertEqual(snap["result"]["total_payout"], 1.5)

    def test_player_and_dealer_blackjack_push(self):
        snap = new_scripted_round([1, 13, 10, 1])
        self.assertTrue(snap["round_over"])
        self.assertEqual(snap["result"]["outcome_labels"], ["push"])
        self.assertEqual(snap["result"]["total_payout"], 0.0)

    # Settlement outcomes.
    def test_stand_win(self):
        # Player 20 vs dealer 16; dealer draws 10 and busts.
        snap = new_scripted_round([10, 10, 9, 7, 10], actions=["stand"])
        self.assertEqual(snap["result"]["outcome_labels"], ["win"])
        self.assertEqual(snap["result"]["total_payout"], 1.0)

    def test_stand_lose(self):
        snap = new_scripted_round([10, 8, 10, 10], actions=["stand"])
        self.assertEqual(snap["result"]["outcome_labels"], ["lose"])
        self.assertEqual(snap["result"]["total_payout"], -1.0)

    def test_push(self):
        snap = new_scripted_round([10, 10, 10, 12], actions=["stand"])
        self.assertEqual(snap["result"]["outcome_labels"], ["push"])
        self.assertEqual(snap["result"]["total_payout"], 0.0)

    def test_player_bust_loses_without_dealer_drawing(self):
        snap = new_scripted_round([10, 8, 9, 7, 5], actions=["hit"])
        self.assertEqual(snap["result"]["outcome_labels"], ["bust"])
        self.assertEqual(snap["result"]["dealer_cards"], ["9", "7"])
        self.assertEqual(snap["result"]["total_payout"], -1.0)

    def test_double_bet_and_one_card_only(self):
        # Player 11 doubles, draws 10, dealer 16 draws 10 and busts.
        snap = new_scripted_round([5, 6, 6, 10, 10, 10], actions=["double"])
        self.assertEqual(snap["hands"][0]["bet"], 2)
        self.assertTrue(snap["hands"][0]["doubled"])
        self.assertEqual(snap["result"]["outcome_labels"], ["win"])
        self.assertEqual(snap["result"]["total_payout"], 2.0)

    def test_surrender_loses_half_bet(self):
        snap = new_scripted_round([10, 6, 9, 7], actions=["surrender"], rules=Rules(allow_surrender=True, late_surrender=True))
        self.assertEqual(snap["result"]["outcome_labels"], ["surrender"])
        self.assertEqual(snap["result"]["total_payout"], -0.5)

    # Rules toggles.
    def test_rule_disable_double(self):
        snap = new_scripted_round([5, 6, 9, 7], rules=Rules(allow_double=False))
        self.assertNotIn("double", snap["available_actions"])

    def test_rule_disable_surrender(self):
        snap = new_scripted_round([5, 6, 9, 7], rules=Rules(allow_surrender=False))
        self.assertNotIn("surrender", snap["available_actions"])

    def test_rule_disable_split(self):
        snap = new_scripted_round([8, 8, 6, 10], rules=Rules(allow_split=False))
        self.assertNotIn("split", snap["available_actions"])

    def test_dealer_hits_soft_17_when_rule_enabled(self):
        # A dealer holding ace and six hits soft 17, then draws ten for hard 17.
        snap = new_scripted_round(
            [10, 8, 1, 6, 10],
            actions=["stand"],
            rules=Rules(dealer_hits_soft_17=True),
            insurance=False,
        )
        self.assertEqual(snap["result"]["dealer_cards"], ["A", "6", "10"])
        self.assertEqual(snap["result"]["dealer_total"], 17)


if __name__ == "__main__":
    unittest.main()
