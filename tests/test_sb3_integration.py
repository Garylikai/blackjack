from __future__ import annotations

import tempfile
import unittest
from unittest.mock import patch

from blackjack_rl.agents.deep import train_maskable_ppo, train_masked_dqn
from blackjack_rl.agents.masked_dqn import MaskedDQN
from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.env import BlackjackGymEnv
from blackjack_rl.experiments.conditions import PRIMARY_CONDITIONS
from blackjack_rl.experiments.evaluation import LearnedPolicyAdapter, evaluate_policy

# Availability checks intentionally import dependencies without using them.
try:
    import torch  # noqa: F401
    from sb3_contrib import MaskablePPO
    from stable_baselines3 import DQN  # noqa: F401
except ImportError:
    HAS_DEEP_DEPENDENCIES = False
else:
    HAS_DEEP_DEPENDENCIES = True


@unittest.skipUnless(
    HAS_DEEP_DEPENDENCIES,
    "requires the local Torch/SB3/sb3-contrib runtime",
)
class SB3IntegrationTests(unittest.TestCase):
    def _dqn_with_replay(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        env = BlackjackGymEnv(rules=rules, seed=1001)
        self.addCleanup(env.close)
        model = MaskedDQN(
            "MlpPolicy", env, learning_starts=0, buffer_size=100,
            batch_size=8, train_freq=1, gradient_steps=0, seed=1001,
            device="cpu",
        )
        model.learn(total_timesteps=16)
        return model, env

    def test_dqn_prediction_rejects_nonfinite_network_values(self):
        model, env = self._dqn_with_replay()
        observation, _ = env.reset()
        with torch.no_grad():
            for parameter in model.q_net.parameters():
                parameter.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "predicted action values"):
            model.predict(observation, deterministic=True)

    def test_dqn_rejects_nonfinite_targets_before_changing_fitted_parameters(self):
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value):
                model, _env = self._dqn_with_replay()
                before = [parameter.detach().clone() for parameter in model.q_net.parameters()]
                with torch.no_grad():
                    for parameter in model.q_net_target.parameters():
                        parameter.fill_(value)
                with self.assertRaisesRegex(FloatingPointError, "target-network action values"):
                    model.train(gradient_steps=1, batch_size=8)
                for parameter, saved in zip(model.q_net.parameters(), before, strict=True):
                    self.assertTrue(torch.equal(parameter, saved))
                self.assertEqual(model._n_updates, 0)

    def test_dqn_rejects_nonfinite_replay_rewards_before_update(self):
        model, _env = self._dqn_with_replay()
        before = [parameter.detach().clone() for parameter in model.q_net.parameters()]
        model.replay_buffer.rewards[:] = float("nan")
        with self.assertRaisesRegex(FloatingPointError, "Bellman targets"):
            model.train(gradient_steps=1, batch_size=8)
        for parameter, saved in zip(model.q_net.parameters(), before, strict=True):
            self.assertTrue(torch.equal(parameter, saved))

    def test_dqn_rejects_nonfinite_gradients_before_optimizer_step(self):
        model, _env = self._dqn_with_replay()
        before = [parameter.detach().clone() for parameter in model.q_net.parameters()]
        parameter = next(model.q_net.parameters())
        handle = parameter.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        try:
            with self.assertRaisesRegex(RuntimeError, "non-finite"):
                model.train(gradient_steps=1, batch_size=8)
        finally:
            handle.remove()
        for parameter, saved in zip(model.q_net.parameters(), before, strict=True):
            self.assertTrue(torch.equal(parameter, saved))

    def test_wrappers_deliver_the_card_seed_to_the_first_environment_reset(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        original_reset = BlackjackGymEnv.reset
        for trainer, extra in (
            (train_masked_dqn, {}),
            (train_maskable_ppo, {"rollout_size": 8}),
        ):
            with self.subTest(trainer=trainer.__name__):
                actual_seeds = []

                def record_reset(env, *, seed=None, options=None, recorded=actual_seeds):
                    if seed is not None:
                        recorded.append(seed)
                    return original_reset(env, seed=seed, options=options)

                with patch.object(BlackjackGymEnv, "reset", record_reset):
                    trainer(
                        transition_budget=16,
                        seed=123,
                        engine_seed=1001,
                        algorithm_seed=2001,
                        rules=rules,
                        checkpoint_interval=16,
                        curve_eval_episodes=0,
                        device="cpu",
                        **extra,
                    )
                self.assertEqual(actual_seeds, [1001])

    def assert_models_equal(self, first, second):
        for agent in (first, second):
            self.assertEqual(agent.metadata["training_device"], "cpu")
            self.assertEqual(agent.metadata["torch_num_threads"], 1)
            self.assertIs(agent.metadata["torch_deterministic_algorithms"], True)
            self.assertIs(agent.metadata["torch_deterministic_warn_only"], False)
        first_state = first.model.policy.state_dict()
        second_state = second.model.policy.state_dict()
        self.assertEqual(first_state.keys(), second_state.keys())
        for key in first_state:
            self.assertTrue(
                torch.equal(first_state[key], second_state[key]),
                msg=f"parameter differs: {key}",
            )

    def test_masked_dqn_short_training_has_no_illegal_action(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        env = BlackjackGymEnv(rules=rules, seed=3)
        model = MaskedDQN(
            "MlpPolicy",
            env,
            gamma=1.0,
            seed=3,
            hit_split_aces=rules.hit_split_aces,
            learning_starts=4,
            buffer_size=200,
            batch_size=8,
            train_freq=1,
            target_update_interval=20,
            device="cpu",
        )
        model.learn(total_timesteps=40)
        self.assertEqual(model.num_timesteps, 40)
        self.assertEqual(env.illegal_action_count, 0)

    def test_maskable_ppo_short_training_has_no_illegal_action(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        env = BlackjackGymEnv(rules=rules, seed=4)
        model = MaskablePPO(
            "MlpPolicy",
            env,
            gamma=1.0,
            n_steps=8,
            batch_size=4,
            n_epochs=1,
            seed=4,
            device="cpu",
        )
        model.learn(total_timesteps=16)
        self.assertEqual(model.num_timesteps, 16)
        self.assertEqual(env.illegal_action_count, 0)

    def test_dqn_wrapper_records_independent_curve_checkpoint(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        with tempfile.TemporaryDirectory() as directory:
            agent = train_masked_dqn(
                transition_budget=40,
                seed=5,
                rules=rules,
                checkpoint_interval=20,
                curve_eval_episodes=10,
                checkpoint_dir=directory,
                device="cpu",
            )
        self.assertEqual(
            [row["checkpoint_decisions"] for row in agent.training_history],
            [20, 40],
        )
        for row in agent.training_history:
            self.assertIn("independent_eval_mean_return", row)
            self.assertEqual(row["independent_eval_illegal_action_count"], 0)

    def test_dqn_absolute_exploration_schedule_is_exported(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double"].rules
        agent = train_masked_dqn(
            transition_budget=40,
            exploration_anneal_decisions=20,
            seed=1001,
            rules=rules,
            checkpoint_interval=40,
            curve_eval_episodes=0,
            device="cpu",
        )
        self.assertEqual(agent.metadata["exploration_anneal_decisions"], 20)
        self.assertEqual(agent.metadata["exploration_fraction"], 0.5)
        result = evaluate_policy(
            policy=LearnedPolicyAdapter("dqn", agent),
            engine_cls=BlackjackEngine,
            rules=rules,
            seed=2001,
            episodes=20,
        )
        self.assertEqual(result["exploration_anneal_decisions"], 20)
        self.assertEqual(result["exploration_fraction"], 0.5)

    def test_ppo_wrapper_records_post_update_curve_checkpoints(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        with tempfile.TemporaryDirectory() as directory:
            agent = train_maskable_ppo(
                transition_budget=16,
                seed=6,
                rules=rules,
                rollout_size=8,
                checkpoint_interval=8,
                curve_eval_episodes=10,
                checkpoint_dir=directory,
                device="cpu",
            )
        self.assertEqual(
            [row["checkpoint_decisions"] for row in agent.training_history],
            [8, 16],
        )
        self.assertEqual(
            [row["actual_training_decisions"] for row in agent.training_history],
            [8, 16],
        )
        for row in agent.training_history:
            self.assertIn("independent_eval_mean_return", row)
            self.assertEqual(row["independent_eval_illegal_action_count"], 0)

    def test_wrappers_are_repeatable_with_named_component_seeds(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        dqn_first = train_masked_dqn(
            transition_budget=160,
            seed=123,
            engine_seed=1001,
            algorithm_seed=2001,
            rules=rules,
            checkpoint_interval=160,
            curve_eval_episodes=0,
            device="cpu",
        )
        dqn_second = train_masked_dqn(
            transition_budget=160,
            seed=123,
            engine_seed=1001,
            algorithm_seed=2001,
            rules=rules,
            checkpoint_interval=160,
            curve_eval_episodes=0,
            device="cpu",
        )
        self.assert_models_equal(dqn_first, dqn_second)

        ppo_first = train_maskable_ppo(
            transition_budget=16,
            seed=123,
            engine_seed=1001,
            algorithm_seed=2001,
            rules=rules,
            rollout_size=8,
            checkpoint_interval=16,
            curve_eval_episodes=0,
            device="cpu",
        )
        ppo_second = train_maskable_ppo(
            transition_budget=16,
            seed=123,
            engine_seed=1001,
            algorithm_seed=2001,
            rules=rules,
            rollout_size=8,
            checkpoint_interval=16,
            curve_eval_episodes=0,
            device="cpu",
        )
        self.assert_models_equal(ppo_first, ppo_second)

    def test_wrappers_override_disabled_determinism_and_multiple_threads(self):
        rules = PRIMARY_CONDITIONS["hit_stand_double_split"].rules
        for trainer, extra in (
            (train_masked_dqn, {}),
            (train_maskable_ppo, {"rollout_size": 8}),
        ):
            with self.subTest(trainer=trainer.__name__):
                torch.set_num_threads(2)
                torch.use_deterministic_algorithms(False)
                agent = trainer(
                    transition_budget=16,
                    rules=rules,
                    checkpoint_interval=16,
                    curve_eval_episodes=0,
                    **extra,
                )
                self.assertEqual(str(agent.model.device), "cpu")
                self.assertEqual(torch.get_num_threads(), 1)
                self.assertTrue(torch.are_deterministic_algorithms_enabled())
                self.assertFalse(torch.is_deterministic_algorithms_warn_only_enabled())


if __name__ == "__main__":
    unittest.main()
