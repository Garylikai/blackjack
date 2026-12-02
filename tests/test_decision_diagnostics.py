from __future__ import annotations

import copy
import unittest
from random import Random

from blackjack_rl.analysis.study import (
    diagnostic_decision_type_rows,
    diagnostic_decision_type_summary,
)
from blackjack_rl.diagnostics.decisions import (
    _rollout_first_action_then_reference,
    evaluate_policy_with_decision_diagnostics,
    paired_payoff_difference,
    verify_decision_diagnostics,
)
from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.env import ACTION_IDS
from blackjack_rl.experiments.evaluation import ReferencePolicyAdapter
from blackjack_rl.experiments.reference import basic_strategy_infinite_s17_policy


class DecisionDiagnosticTests(unittest.TestCase):
    def test_diagnostic_verification_handles_rounds_without_decisions(self) -> None:
        class NaturalOnlyEngine(BlackjackEngine):
            def new_round(self, bet, **kwargs):
                del kwargs
                return super().new_round(
                    bet, player_cards=[1, 10], dealer_cards=[8, 7],
                )

        result = evaluate_policy_with_decision_diagnostics(
            policy=ReferencePolicyAdapter("basic_strategy_s17", basic_strategy_infinite_s17_policy),
            engine_cls=NaturalOnlyEngine, rules=engine_rules(), seed=91, episodes=2,
            reference_policy=basic_strategy_infinite_s17_policy,
        )
        self.assertEqual(result.summary["diagnostic_decisions"], 0)
        self.assertIsNone(result.summary["agreement_rate"])
        verify_decision_diagnostics(result.summary, result.state_cells)

    def test_decision_type_analysis_zero_fills_unobserved_categories(self) -> None:
        base = {
            "condition": "hit_stand_double",
            "deck": "finite_6deck",
            "agent": "mc",
            "diagnostic_episodes": "10",
            "diagnostic_decisions": "20",
            "negative_difference_count": "0",
        }
        state_cells = [
            {
                **base,
                "seed": "1001",
                "error_type": "agreement",
                "visits": "16",
                "disagreements": "0",
                "positive_difference_count": "0",
                "paired_payoff_difference_sum": "0",
            },
            {
                **base,
                "seed": "1001",
                "error_type": "missed_double",
                "visits": "4",
                "disagreements": "4",
                "positive_difference_count": "4",
                "paired_payoff_difference_sum": "2",
            },
            {
                **base,
                "seed": "1002",
                "error_type": "agreement",
                "visits": "20",
                "disagreements": "0",
                "positive_difference_count": "0",
                "paired_payoff_difference_sum": "0",
            },
        ]
        by_seed = diagnostic_decision_type_rows(state_cells)
        self.assertEqual(len(by_seed), 10)
        missing_category = next(
            row
            for row in by_seed
            if row["seed"] == 1002 and row["decision_type"] == "nonreference_double"
        )
        self.assertEqual(missing_category["visits"], 0)
        summary = diagnostic_decision_type_summary(by_seed)
        missed_double = next(
            row
            for row in summary
            if row["decision_type"] == "missed_double"
            and row["statistic"] == "disagreements_per_round"
        )
        self.assertAlmostEqual(missed_double["mean"], 0.2)

    def test_counterfactual_branch_does_not_mutate_source_engine(self) -> None:
        engine = BlackjackEngine(seed=1)
        snapshot = engine.new_round(
            1,
            player_cards=[5, 6],
            dealer_cards=[6, 10],
            future_cards=[10, 10],
        )
        before_state = copy.deepcopy(engine.state)
        before_draws = list(engine._scripted_draws)
        payout = _rollout_first_action_then_reference(
            engine=engine,
            first_action_id=ACTION_IDS["double"],
            reference_policy=basic_strategy_infinite_s17_policy,
            reference_rng=Random(123),
        )
        self.assertEqual(payout, 2.0)
        self.assertEqual(engine.state, before_state)
        self.assertEqual(engine._scripted_draws, before_draws)
        self.assertFalse(bool(snapshot["round_over"]))

    def test_paired_difference_has_expected_sign_in_scripted_round(self) -> None:
        engine = BlackjackEngine(seed=1)
        engine.new_round(
            1,
            player_cards=[5, 6],
            dealer_cards=[6, 10],
            future_cards=[10, 10],
        )
        reference, learned, difference = paired_payoff_difference(
            engine=engine,
            learned_action_id=ACTION_IDS["hit"],
            reference_action_id=ACTION_IDS["double"],
            reference_policy=basic_strategy_infinite_s17_policy,
            diagnostic_seed=123,
        )
        self.assertEqual(reference, 2.0)
        self.assertEqual(learned, 1.0)
        self.assertEqual(difference, 1.0)

    def test_reference_policy_has_zero_disagreement_and_zero_difference(self) -> None:
        policy = ReferencePolicyAdapter(
            name="basic_strategy_s17",
            policy_fn=basic_strategy_infinite_s17_policy,
        )
        result = evaluate_policy_with_decision_diagnostics(
            policy=policy,
            engine_cls=BlackjackEngine,
            rules=engine_rules(),
            seed=91,
            episodes=200,
            reference_policy=basic_strategy_infinite_s17_policy,
        )
        self.assertEqual(result.summary["disagreement_count"], 0)
        self.assertEqual(result.summary["paired_payoff_difference_sum"], 0.0)
        self.assertTrue(
            all(
                row["paired_payoff_difference_sum"] == 0.0 for row in result.state_cells
            )
        )

    def test_paired_difference_can_be_negative_on_realized_cards(self) -> None:
        engine = BlackjackEngine(seed=1)
        engine.new_round(
            1,
            player_cards=[5, 6],
            dealer_cards=[6, 10],
            future_cards=[1, 5],
        )
        reference, learned, difference = paired_payoff_difference(
            engine=engine,
            learned_action_id=ACTION_IDS["hit"],
            reference_action_id=ACTION_IDS["double"],
            reference_policy=basic_strategy_infinite_s17_policy,
            diagnostic_seed=123,
        )
        self.assertEqual(reference, -2.0)
        self.assertEqual(learned, -1.0)
        self.assertEqual(difference, -1.0)

    def test_round_normalization_includes_automatically_resolved_rounds(self) -> None:
        class AlternatingNaturalEngine(BlackjackEngine):
            rounds_dealt = 0

            def new_round(self, bet=1, **kwargs):
                del kwargs
                self.rounds_dealt += 1
                return super().new_round(
                    bet,
                    player_cards=([5, 6] if self.rounds_dealt % 2 else [1, 10]),
                    dealer_cards=[6, 10],
                    future_cards=[10, 10],
                )

        def always_stand(snapshot, rng):
            del snapshot, rng
            return "stand"

        result = evaluate_policy_with_decision_diagnostics(
            policy=ReferencePolicyAdapter("always_stand", always_stand),
            engine_cls=AlternatingNaturalEngine,
            rules=engine_rules(),
            seed=1001,
            episodes=4,
            reference_policy=basic_strategy_infinite_s17_policy,
        )
        self.assertEqual(result.summary["diagnostic_decisions"], 2)
        self.assertEqual(result.summary["paired_payoff_difference_sum"], 2.0)
        self.assertEqual(result.summary["paired_payoff_difference_square_sum"], 2.0)
        self.assertEqual(result.summary["paired_payoff_difference_per_round"], 0.5)
        self.assertEqual(result.summary["paired_payoff_difference_per_decision"], 1.0)
        self.assertEqual(result.summary["positive_difference_count"], 2)


def engine_rules():
    from blackjack_rl.engine.base import Rules

    return Rules(
        allow_double=True,
        allow_split=True,
        allow_surrender=False,
        allow_insurance=False,
    )


if __name__ == "__main__":
    unittest.main()
