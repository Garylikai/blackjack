from __future__ import annotations

import unittest

import numpy as np

from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.env import (
    ACTION_IDS,
    BlackjackGymEnv,
    action_mask_from_snapshot,
    action_masks_from_observation,
    encode_snapshot,
)
from blackjack_rl.experiments.conditions import PRIMARY_CONDITIONS

# Availability checks intentionally import dependencies without using them.
try:
    import gymnasium  # noqa: F401
except ImportError:
    HAS_GYMNASIUM = False
else:
    HAS_GYMNASIUM = True


class SharedEncodingTests(unittest.TestCase):
    def test_observation_reconstructs_snapshot_mask(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        engine = BlackjackEngine(rules=rules, seed=1)
        snapshot = engine.new_round(
            1,
            player_cards=[8, 8],
            dealer_cards=[6, 10],
            future_cards=[2, 3],
        )
        direct = action_mask_from_snapshot(snapshot)
        reconstructed = action_masks_from_observation(encode_snapshot(snapshot))
        np.testing.assert_array_equal(direct, reconstructed)

    def test_c1_c2_c3_masks_match_protocol(self):
        expected = {
            "hit_stand": [True, True, False, False],
            "hit_stand_double": [True, True, True, False],
            "hit_stand_double_split": [True, True, True, True],
        }
        for name, target in expected.items():
            engine = BlackjackEngine(
                rules=PRIMARY_CONDITIONS[name].rules,
                seed=1,
            )
            snapshot = engine.new_round(
                1,
                player_cards=[8, 8],
                dealer_cards=[6, 10],
                future_cards=[2, 3],
            )
            self.assertEqual(
                action_mask_from_snapshot(snapshot).tolist(),
                target,
            )


@unittest.skipUnless(HAS_GYMNASIUM, "gymnasium is an optional deep dependency")
class GymEnvironmentTests(unittest.TestCase):
    def test_intermediate_reward_is_zero_and_terminal_is_round_total(self):
        env = BlackjackGymEnv(
            rules=PRIMARY_CONDITIONS["hit_stand"].rules,
            seed=1,
        )
        _obs, _info = env.reset(
            options={
                "player_cards": [5, 6],
                "dealer_cards": [10, 6],
                "future_cards": [5, 10],
            }
        )
        _obs, reward, terminated, truncated, _info = env.step(ACTION_IDS["hit"])
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        self.assertFalse(truncated)

        _obs, reward, terminated, truncated, info = env.step(ACTION_IDS["stand"])
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertEqual(reward, info["result"]["total_payout"])

    def test_split_is_one_episode_with_one_terminal_total_payout(self):
        env = BlackjackGymEnv(
            rules=PRIMARY_CONDITIONS["hit_stand_double_split"].rules,
            seed=1,
        )
        env.reset(
            options={
                "player_cards": [8, 8],
                "dealer_cards": [6, 10],
                "future_cards": [2, 3, 10],
            }
        )
        _obs, reward, terminated, _truncated, _info = env.step(ACTION_IDS["split"])
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        env.step(ACTION_IDS["stand"])
        _obs, reward, terminated, _truncated, info = env.step(ACTION_IDS["stand"])
        self.assertTrue(terminated)
        self.assertEqual(reward, info["result"]["total_payout"])
        self.assertEqual(len(info["result"]["player_hands"]), 2)

    def test_illegal_action_is_rejected_not_penalized(self):
        env = BlackjackGymEnv(
            rules=PRIMARY_CONDITIONS["hit_stand"].rules,
            seed=1,
        )
        env.reset(
            options={
                "player_cards": [8, 8],
                "dealer_cards": [6, 10],
                "future_cards": [2, 3],
            }
        )
        with self.assertRaisesRegex(ValueError, "illegal action"):
            env.step(ACTION_IDS["split"])
        self.assertEqual(env.illegal_action_count, 1)


if __name__ == "__main__":
    unittest.main()
