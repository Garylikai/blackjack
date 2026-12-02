from __future__ import annotations

import unittest
from fractions import Fraction
from random import Random

from blackjack_rl.diagnostics.opening import evaluate_opening_actions
from blackjack_rl.experiments.evaluation import ReferencePolicyAdapter
from blackjack_rl.experiments.reference import basic_strategy_infinite_s17_policy
from blackjack_rl.validation.opening_oracle import (
    IndependentOpeningOracle,
    generate_opening_oracle_tables,
    opening_snapshot,
)
from blackjack_rl.validation.oracle import action_values


def always_double(snapshot: dict, rng: Random) -> str:
    del snapshot, rng
    return "double"


class ExactOpeningBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tables = generate_opening_oracle_tables()

    def test_complete_tables_match_basic_strategy_and_expected_mass(self) -> None:
        condition_names = {
            "C1": "hit_stand",
            "C2": "hit_stand_double",
            "C3": "hit_stand_double_split",
        }
        self.assertEqual(
            {condition: len(rows) for condition, rows in self.tables.items()},
            {"C1": 260, "C2": 260, "C3": 330},
        )
        for condition, rows in self.tables.items():
            decision_mass = sum(
                (
                    Fraction(row["initial_deal_probability_fraction"])
                    for row in rows
                ),
                Fraction(0),
            )
            self.assertEqual(decision_mass, Fraction(25_921, 28_561))
            for row in rows:
                snapshot = opening_snapshot(
                    row["representative_player_card_1"],
                    row["representative_player_card_2"],
                    row["dealer_upcard"],
                    condition_names[condition],
                )
                action = basic_strategy_infinite_s17_policy(snapshot, Random(0))
                self.assertIn(action, row["optimal_actions"])

    def test_nonpair_values_match_existing_independent_oracle(self) -> None:
        new = IndependentOpeningOracle(6).opening(5, 6, "C2")
        old = action_values((5, 6), 6, allow_double=True)
        self.assertAlmostEqual(float(new.stand), old["stand"], places=12)
        self.assertAlmostEqual(float(new.hit), old["hit"], places=12)
        self.assertAlmostEqual(float(new.double), old["double"], places=12)
        self.assertEqual(new.optimal_actions(), ("double",))

    def test_split_value_obeys_shared_resplit_limit(self) -> None:
        oracle = IndependentOpeningOracle(6)
        self.assertGreater(
            oracle._split_value(8, (), 3),
            oracle._split_value(8, (), 1),
        )
        self.assertEqual(
            oracle._split_value(1, (), 3),
            oracle._split_value(1, (), 1),
        )

    def test_policy_gap_is_zero_for_known_optimal_double(self) -> None:
        values = IndependentOpeningOracle(6).opening(5, 6, "C2")
        row = {
            "condition": "C2",
            "encoded_state": [],
            "representative_player_card_1": 5,
            "representative_player_card_2": 6,
            "dealer_upcard": 6,
            "pair_origin": "nonpair_only",
            "initial_deal_probability_fraction": "1",
            "legal_actions": ["stand", "hit", "double"],
            "optimal_actions": list(values.optimal_actions()),
            "value_stand_fraction": str(values.stand),
            "value_hit_fraction": str(values.hit),
            "value_double_fraction": str(values.double),
            "value_split_fraction": None,
        }
        result = evaluate_opening_actions(
            policy=ReferencePolicyAdapter("always_double", always_double),
            condition_name="hit_stand_double",
            public_seed=1001,
            oracle_rows=[row],
        )
        self.assertEqual(
            Fraction(
                result.summary[
                    "opening_first_action_gap_per_round_fraction"
                ]
            ),
            0,
        )
        self.assertEqual(result.summary["optimal_first_action_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
