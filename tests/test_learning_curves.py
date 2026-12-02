from __future__ import annotations

import unittest

from blackjack_rl.experiments.learning_curves import (
    FROZEN_CURVE_EVAL_EPISODES,
    FROZEN_CURVE_INTERVAL,
    curve_evaluation_seed,
)


class FrozenLearningCurveProtocolTests(unittest.TestCase):
    def test_frozen_defaults(self):
        self.assertEqual(FROZEN_CURVE_INTERVAL, 10_000)
        self.assertEqual(FROZEN_CURVE_EVAL_EPISODES, 2_000)

    def test_seed_is_paired_across_algorithms_and_conditions(self):
        seed = curve_evaluation_seed(
            training_seed=3,
            checkpoint_decisions=40_000,
        )
        repeated = curve_evaluation_seed(
            training_seed=3,
            checkpoint_decisions=40_000,
        )
        other_checkpoint = curve_evaluation_seed(
            training_seed=3,
            checkpoint_decisions=50_000,
        )
        self.assertEqual(seed, repeated)
        self.assertNotEqual(seed, other_checkpoint)


if __name__ == "__main__":
    unittest.main()
