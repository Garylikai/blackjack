from __future__ import annotations

import unittest

from blackjack_rl.analysis.study import (
    _return_fraction,
    capital_gamma,
    capital_gamma_rows,
)


class CapitalGammaConventionTests(unittest.TestCase):
    def test_known_sign_and_components(self) -> None:
        learner_c1 = -0.20
        learner_c3 = -0.12
        basic_c1 = -0.10
        basic_c3 = 0.02
        delta_learner = learner_c3 - learner_c1
        delta_basic = basic_c3 - basic_c1

        self.assertAlmostEqual(delta_learner, 0.08)
        self.assertAlmostEqual(delta_basic, 0.12)
        self.assertAlmostEqual(capital_gamma(delta_learner, delta_basic), 0.04)

    def test_negative_value_means_learner_improved_more(self) -> None:
        self.assertAlmostEqual(capital_gamma(0.20, 0.05), -0.15)


    def test_equal_decimal_improvements_are_an_exact_zero(self) -> None:
        rows = []
        for agent, first, last in (("mc", "0.10", "0.11"), ("basic_strategy_s17", "0.20", "0.21")):
            for condition, value in (("hit_stand", first), ("hit_stand_double_split", last)):
                rows.append({"agent": agent, "condition": condition, "deck": "infinite",
                             "seed": "1001", "observation_mode": "hidden", "mean_return": value})
        self.assertEqual(capital_gamma_rows(rows)[0]["capital_gamma"], 0.0)

    def test_payoff_totals_preserve_exact_means_and_zero_interactions(self) -> None:
        base_c1 = _return_fraction({"mean_return": "0.10", "total_net_return": "2000.0", "eval_episodes": "20000"})
        base_c3 = _return_fraction({"mean_return": "0.11", "total_net_return": "2200.0", "eval_episodes": "20000"})
        count_c1 = _return_fraction({"mean_return": "0.20", "total_net_return": "4000.0", "eval_episodes": "20000"})
        count_c3 = _return_fraction({"mean_return": "0.21", "total_net_return": "4200.0", "eval_episodes": "20000"})
        self.assertEqual(float((count_c3 - count_c1) - (base_c3 - base_c1)), 0.0)

if __name__ == "__main__":
    unittest.main()
