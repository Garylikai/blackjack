from __future__ import annotations

import unittest

import numpy as np

from blackjack_rl.agents.masked_dqn import (
    masked_argmax_numpy,
    masked_max_numpy,
    sample_uniform_legal,
)
from blackjack_rl.env import BASE_OBS_DIM


class MaskedDQNMathTests(unittest.TestCase):
    def test_greedy_selection_ignores_highest_illegal_action(self):
        q_values = np.asarray([[1.0, 2.0, 999.0, 500.0]])
        masks = np.asarray([[True, True, False, False]])
        self.assertEqual(int(masked_argmax_numpy(q_values, masks)[0]), 1)

    def test_td_target_maximum_ignores_highest_illegal_action(self):
        q_values = np.asarray([[3.0, 4.0, 1000.0, 900.0]])
        masks = np.asarray([[True, True, False, False]])
        self.assertEqual(float(masked_max_numpy(q_values, masks)[0]), 4.0)

    def test_all_legal_case_matches_stock_maximum(self):
        q_values = np.asarray([[3.0, -2.0, 7.0, 1.0]])
        masks = np.ones_like(q_values, dtype=bool)
        np.testing.assert_array_equal(
            masked_argmax_numpy(q_values, masks),
            np.argmax(q_values, axis=1),
        )
        np.testing.assert_allclose(
            masked_max_numpy(q_values, masks),
            np.max(q_values, axis=1),
        )

    def test_uniform_warmup_never_samples_illegal_actions(self):
        observation = np.zeros((500, BASE_OBS_DIM), dtype=np.float32)
        observation[:, 0] = 0.4
        observation[:, 1] = 0.6
        actions = sample_uniform_legal(
            observation,
            np.random.default_rng(12),
        )
        self.assertTrue(np.all(np.isin(actions, [0, 1])))

    def test_mask_requires_one_legal_action(self):
        with self.assertRaisesRegex(ValueError, "legal action"):
            masked_max_numpy(
                np.zeros((1, 4)),
                np.zeros((1, 4), dtype=bool),
            )

    def test_masked_value_helpers_reject_nonfinite_raw_values(self):
        mask = np.asarray([[True, True, False, False]])
        for function in (masked_argmax_numpy, masked_max_numpy):
            for value in (np.nan, np.inf, -np.inf):
                for index in (0, 3):
                    with self.subTest(function=function.__name__, value=value, index=index):
                        q_values = np.zeros((1, 4))
                        q_values[0, index] = value
                        with self.assertRaisesRegex(FloatingPointError, "finite"):
                            function(q_values, mask)


if __name__ == "__main__":
    unittest.main()
