from __future__ import annotations

import unittest
from random import Random

from blackjack_rl.analysis.study import action_opportunity_rows
from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.experiments.conditions import get_condition
from blackjack_rl.experiments.evaluation import (
    ReferencePolicyAdapter,
    evaluate_policy,
    verify_evaluation_metrics,
)
from blackjack_rl.experiments.reference import threshold_17_policy


def double_when_legal(snapshot: dict, rng: Random) -> str:
    if "double" in snapshot["available_actions"]:
        return "double"
    return threshold_17_policy(snapshot, rng)


def split_when_legal(snapshot: dict, rng: Random) -> str:
    if "split" in snapshot["available_actions"]:
        return "split"
    return threshold_17_policy(snapshot, rng)


class LegalOpportunityTests(unittest.TestCase):
    def test_all_natural_rounds_have_valid_zero_decision_metrics(self) -> None:
        class AlwaysNatural(BlackjackEngine):
            def new_round(self, initial_bet=1):
                # Each deal is player A,10 and dealer 8,9, with no decisions.
                self._ranks = iter([1, 10, 8, 9])
                return super().new_round(initial_bet)

            def draw_rank(self):
                return next(self._ranks)

        result = evaluate_policy(
            policy=ReferencePolicyAdapter("threshold_17", threshold_17_policy),
            engine_cls=AlwaysNatural, rules=get_condition("hit_stand").rules,
            seed=1001, episodes=1,
        )
        self.assertEqual(result["evaluation_transitions"], 0)
        self.assertEqual(result["mean_return"], 1.5)
        self.assertIsNone(result["stand_use_given_legal_rate"])
        self.assertIsNone(result["basic_strategy_agreement_rate"])
        verify_evaluation_metrics(result, count_buckets_expected=False)

    def test_analysis_includes_c2_double_and_c3_double_and_split(self) -> None:
        common = {
            "observation_mode": "hidden",
            "agent": "mc",
            "deck": "infinite",
            "seed": "1001",
            "evaluation_transitions": "100",
            "double_count": "4",
            "double_legal_opportunity_count": "10",
            "split_count": "2",
            "split_legal_opportunity_count": "5",
        }
        rows = action_opportunity_rows(
            [
                {**common, "condition": "hit_stand_double"},
                {**common, "condition": "hit_stand_double_split"},
            ]
        )
        self.assertEqual(
            {(row["condition"], row["action"]) for row in rows},
            {
                ("hit_stand_double", "double"),
                ("hit_stand_double_split", "double"),
                ("hit_stand_double_split", "split"),
            },
        )

    def test_double_chosen_over_legal_opportunities(self) -> None:
        result = evaluate_policy(
            policy=ReferencePolicyAdapter("double_when_legal", double_when_legal),
            engine_cls=BlackjackEngine,
            rules=get_condition("hit_stand_double").rules,
            seed=1001,
            episodes=500,
        )
        self.assertGreater(result["double_legal_opportunity_count"], 0)
        self.assertEqual(
            result["double_count"],
            result["double_legal_opportunity_count"],
        )
        self.assertEqual(result["double_use_given_legal_rate"], 1.0)

    def test_split_chosen_over_legal_opportunities(self) -> None:
        result = evaluate_policy(
            policy=ReferencePolicyAdapter("split_when_legal", split_when_legal),
            engine_cls=BlackjackEngine,
            rules=get_condition("hit_stand_double_split").rules,
            seed=1002,
            episodes=500,
        )
        self.assertGreater(result["split_legal_opportunity_count"], 0)
        self.assertEqual(
            result["split_count"],
            result["split_legal_opportunity_count"],
        )
        self.assertEqual(result["split_use_given_legal_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
