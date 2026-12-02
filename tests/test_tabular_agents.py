from __future__ import annotations

import unittest
from random import Random

import numpy as np
import pytest

from blackjack_rl.agents.tabular import (
    _behavior_action,
    train_first_visit_mc,
    train_off_policy_mc,
    train_q_learning,
    train_sarsa,
)
from blackjack_rl.experiments.conditions import PRIMARY_CONDITIONS


@pytest.mark.parametrize("epsilon, draw, expected", [(0.0, 0.0, (1, 1.0)), (1.0, 0.5, (1, 0.5))])
def test_behavior_sampling_excludes_zero_probability_and_upper_boundary(epsilon, draw, expected):
    class BoundaryRandom(Random):
        def random(self):
            return draw

    state = (12, 6, 0, 0, 0, 0, 0, 0, 1, 0)
    q = {state: np.asarray([0.0, 1.0, 0.0, 0.0])}
    assert _behavior_action(q, state, [0, 1], epsilon, BoundaryRandom()) == expected


class TabularProtocolTests(unittest.TestCase):
    def test_all_four_methods_share_round_terminal_objective(self):
        trainers = (
            train_first_visit_mc,
            train_off_policy_mc,
            train_sarsa,
            train_q_learning,
        )
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        for trainer in trainers:
            result = trainer(
                transition_budget=80,
                seed=5,
                rules=rules,
                checkpoint_interval=40,
            )
            self.assertGreaterEqual(result.metadata["transitions"], 80)
            self.assertEqual(result.metadata["gamma"], 1.0)
            self.assertEqual(
                result.metadata["reward_definition"],
                "round-terminal total net payout",
            )
            self.assertEqual(
                result.metadata["credit_assignment"],
                "single common episodic reward stream",
            )
            self.assertTrue(result.training_history)

    def test_nonunit_gamma_is_rejected_before_training(self):
        with self.assertRaisesRegex(ValueError, "fixes gamma=1"):
            train_q_learning(
                transition_budget=10,
                gamma=0.99,
                rules=PRIMARY_CONDITIONS["hit_stand"].rules,
            )

    def test_seed_reproduces_q_learning(self):
        kwargs = {
            "transition_budget": 100,
            "seed": 13,
            "rules": PRIMARY_CONDITIONS["hit_stand_double"].rules,
            "checkpoint_interval": 50,
        }
        first = train_q_learning(**kwargs)
        second = train_q_learning(**kwargs)
        self.assertEqual(first.policy, second.policy)
        self.assertEqual(first.metadata["transitions"], second.metadata["transitions"])

    def test_scheduled_curve_nodes_use_planned_and_actual_decisions(self):
        calls = []

        def evaluator(planned, actual, policy):
            calls.append((planned, actual, len(policy)))
            return {
                "independent_eval_mean_return": planned / 1_000.0,
                "independent_eval_illegal_action_count": 0,
            }

        result = train_q_learning(
            transition_budget=80,
            seed=23,
            rules=PRIMARY_CONDITIONS["hit_stand_double_split"].rules,
            checkpoint_interval=40,
            checkpoint_evaluator=evaluator,
        )
        self.assertEqual(
            [row["checkpoint_decisions"] for row in result.training_history],
            [40, 80],
        )
        self.assertEqual([planned for planned, _actual, _n in calls], [40, 80])
        for row in result.training_history:
            self.assertGreaterEqual(
                row["actual_training_decisions"],
                row["checkpoint_decisions"],
            )
            self.assertEqual(row["independent_eval_illegal_action_count"], 0)

    def test_budget_below_first_curve_node_has_no_history(self):
        result = train_first_visit_mc(
            transition_budget=30,
            seed=29,
            rules=PRIMARY_CONDITIONS["hit_stand"].rules,
            checkpoint_interval=40,
        )
        self.assertEqual(result.training_history, [])

    def test_tabular_metadata_contains_training_audit_fields(self):
        result = train_sarsa(
            transition_budget=40,
            seed=31,
            rules=PRIMARY_CONDITIONS["hit_stand"].rules,
            checkpoint_interval=20,
        )
        self.assertEqual(result.metadata["training_illegal_action_count"], 0)
        self.assertEqual(
            result.metadata["episodes"],
            result.metadata["decision_training_episodes"]
            + result.metadata["auto_resolved_training_rounds"],
        )


if __name__ == "__main__":
    unittest.main()
