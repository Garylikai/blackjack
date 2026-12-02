"""Study wrappers for SB3-based masked DQN and MaskablePPO."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from random import Random
from time import perf_counter
from typing import Any

import numpy as np

from blackjack_rl.agents.masked_dqn import MaskedDQN, require_sb3
from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.env import (
    BlackjackGymEnv,
    action_mask_from_snapshot,
    encode_snapshot,
)
from blackjack_rl.experiments.conditions import PROTOCOL_ID, validate_primary_rules
from blackjack_rl.experiments.learning_curves import (
    FROZEN_CURVE_EVAL_EPISODES,
    FROZEN_CURVE_INTERVAL,
    evaluate_curve_checkpoint,
)

try:
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.callbacks import BaseCallback
except ImportError as exc:
    BaseCallback = object  # type: ignore[misc,assignment]
    MaskablePPO = None  # type: ignore[misc,assignment]
    _PPO_IMPORT_ERROR: ImportError | None = exc
else:
    _PPO_IMPORT_ERROR = None

# Player decisions per PPO rollout, as specified in the manuscript.
PPO_ROLLOUT_SIZE = 1_600


def require_maskable_ppo() -> None:
    if _PPO_IMPORT_ERROR is not None:
        raise ImportError(
            "MaskablePPO requires torch, gymnasium, stable-baselines3, and "
            "sb3-contrib; install the dependencies in requirements.txt"
        ) from _PPO_IMPORT_ERROR


def _schedule_value(value: Any) -> float:
    return float(value(1.0)) if callable(value) else float(value)


def _configure_neural_runtime() -> None:
    """Use one CPU thread and require deterministic PyTorch operations.

    These are process-wide PyTorch settings. Seeds control random draws,
    while deterministic operations control how those draws and inputs
    are processed. Identical results are still not promised across
    software or hardware changes.
    """
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=False)


def _neural_runtime_record(model: Any) -> dict[str, Any]:
    """Record the settings actually used by a fitted neural model."""
    import torch

    return {
        "training_device": str(model.device),
        "torch_num_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "torch_deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
    }


def _validate_curve_settings(
    checkpoint_interval: int,
    curve_eval_episodes: int,
) -> None:
    if checkpoint_interval <= 0:
        raise ValueError("checkpoint_interval must be positive")
    if curve_eval_episodes < 0:
        raise ValueError("curve_eval_episodes must be nonnegative")


@dataclass
class SB3BlackjackAgent:
    name: str
    model: Any
    rules: Rules
    metadata: dict[str, Any] = field(default_factory=dict)
    training_history: list[dict[str, Any]] = field(default_factory=list)
    observe_count: bool = False

    def act(self, snapshot: dict[str, object]) -> int:
        # $O_t$.
        observation = encode_snapshot(snapshot, observe_count=self.observe_count)
        action_mask = action_mask_from_snapshot(snapshot)
        action, _ = self.model.predict(
            observation,
            deterministic=True,
            action_masks=action_mask,
        )
        return int(action)

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: dict[str, object],
        rng: Random,
    ) -> int:
        del engine, rng
        return self.act(snapshot)

    def save(self, path: str) -> None:
        self.model.save(path)


if _PPO_IMPORT_ERROR is None:

    class ProtocolProgressCallback(BaseCallback):
        """Save checkpoints and optional independent learning-curve evaluations."""

        def __init__(
            self,
            *,
            agent_name: str,
            rules: Rules,
            engine_cls: type[BlackjackEngine],
            engine_kwargs: dict[str, object] | None,
            training_env: BlackjackGymEnv,
            seed: int,
            interval: int,
            checkpoint_dir: str | None,
            curve_eval_episodes: int,
            verbose: int = 0,
        ):
            super().__init__(verbose=verbose)
            self.agent_name = agent_name
            self.rules = rules
            self.engine_cls = engine_cls
            self.engine_kwargs = dict(engine_kwargs or {})
            self.blackjack_training_env = training_env
            self.seed = seed
            self.interval = interval
            self.checkpoint_dir = checkpoint_dir
            self.curve_eval_episodes = curve_eval_episodes
            self.next_checkpoint = interval
            self.pending_checkpoints: list[int] = []
            self.history: list[dict[str, Any]] = []
            self.curve_eval_wall_seconds = 0.0
            self.checkpoint_save_wall_seconds = 0.0

        def _flush_pending_checkpoints(self) -> None:
            if not self.pending_checkpoints:
                return
            actual_decisions = int(self.num_timesteps)
            agent = SB3BlackjackAgent(
                name=self.agent_name,
                model=self.model,
                rules=self.rules,
                observe_count=self.blackjack_training_env.observe_count,
            )
            for checkpoint_decisions in self.pending_checkpoints:
                row: dict[str, Any] = {
                    "checkpoint_decisions": checkpoint_decisions,
                    "actual_training_decisions": actual_decisions,
                    "checkpoint_overshoot": (actual_decisions - checkpoint_decisions),
                    "completed_training_rounds": int(
                        self.blackjack_training_env.completed_rounds
                    ),
                    "decision_training_rounds": int(
                        self.blackjack_training_env.completed_rounds
                        - self.blackjack_training_env.auto_resolved_rounds
                    ),
                    "auto_resolved_training_rounds": int(
                        self.blackjack_training_env.auto_resolved_rounds
                    ),
                }
                if self.curve_eval_episodes > 0:
                    evaluation = evaluate_curve_checkpoint(
                        policy=agent,
                        engine_cls=self.engine_cls,
                        rules=self.rules,
                        engine_kwargs=self.engine_kwargs,
                        training_seed=self.seed,
                        checkpoint_decisions=checkpoint_decisions,
                        actual_training_decisions=actual_decisions,
                        episodes=self.curve_eval_episodes,
                    )
                    self.curve_eval_wall_seconds += float(
                        evaluation["curve_eval_wall_seconds"]
                    )
                    row.update(evaluation)
                if self.checkpoint_dir:
                    os.makedirs(self.checkpoint_dir, exist_ok=True)
                    save_start = perf_counter()
                    self.model.save(
                        os.path.join(
                            self.checkpoint_dir,
                            (f"{self.agent_name}_{checkpoint_decisions:09d}"),
                        )
                    )
                    self.checkpoint_save_wall_seconds += perf_counter() - save_start
                self.history.append(row)
            self.pending_checkpoints.clear()

        def _on_rollout_start(self) -> None:
            # This runs after the preceding rollout's optimizer update.
            # PPO checkpoints can exceed a planned 10,000-decision point by at most one 1,600-decision rollout.
            # Both counts are checked.
            self._flush_pending_checkpoints()

        def _on_step(self) -> bool:
            while self.next_checkpoint <= self.num_timesteps:
                self.pending_checkpoints.append(self.next_checkpoint)
                self.next_checkpoint += self.interval
            return True

        def _on_training_end(self) -> None:
            # Record the final checkpoint after the last optimizer update.
            self._flush_pending_checkpoints()


else:

    class ProtocolProgressCallback:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object):
            require_maskable_ppo()


def _callback(
    *,
    agent_name: str,
    rules: Rules,
    engine_cls: type[BlackjackEngine],
    engine_kwargs: dict[str, object] | None,
    training_env: BlackjackGymEnv,
    seed: int,
    checkpoint_interval: int,
    checkpoint_dir: str | None,
    curve_eval_episodes: int,
) -> ProtocolProgressCallback:
    return ProtocolProgressCallback(
        agent_name=agent_name,
        rules=rules,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        training_env=training_env,
        seed=seed,
        interval=checkpoint_interval,
        checkpoint_dir=checkpoint_dir,
        curve_eval_episodes=curve_eval_episodes,
    )


def train_masked_dqn(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    algorithm_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    gamma: float = 1.0,  # Discount $\gamma=1$.
    device: str = "cpu",
    checkpoint_interval: int = FROZEN_CURVE_INTERVAL,
    checkpoint_dir: str | None = None,
    curve_eval_episodes: int = FROZEN_CURVE_EVAL_EPISODES,
    exploration_anneal_decisions: int | None = None,
    verbose: int = 0,
) -> SB3BlackjackAgent:
    require_sb3()
    _configure_neural_runtime()
    rules_obj = rules or Rules(
        allow_surrender=False,
        allow_insurance=False,
    )
    validate_primary_rules(rules_obj)
    if not np.isclose(gamma, 1.0):
        raise ValueError("The study fixes gamma=1 for all six algorithms")
    _validate_curve_settings(checkpoint_interval, curve_eval_episodes)
    if exploration_anneal_decisions is not None and (
        isinstance(exploration_anneal_decisions, bool)
        or not isinstance(exploration_anneal_decisions, int)
        or exploration_anneal_decisions <= 0
        or exploration_anneal_decisions > transition_budget
    ):
        raise ValueError(
            "exploration_anneal_decisions must be an integer in "
            "[1, transition_budget]"
        )

    engine_seed_value = seed if engine_seed is None else engine_seed
    algorithm_seed_value = seed if algorithm_seed is None else algorithm_seed
    env = BlackjackGymEnv(
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        seed=engine_seed_value,
        observe_count=observe_count,
    )
    callback = _callback(
        agent_name="dqn",
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        training_env=env,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_dir=checkpoint_dir,
        curve_eval_episodes=curve_eval_episodes,
    )
    model_kwargs: dict[str, Any] = {}
    if exploration_anneal_decisions is not None:
        model_kwargs["exploration_fraction"] = (
            exploration_anneal_decisions / transition_budget
        )
    model = MaskedDQN(
        "MlpPolicy",
        env,
        gamma=gamma,
        seed=algorithm_seed_value,
        device=device,
        verbose=verbose,
        hit_split_aces=rules_obj.hit_split_aces,
        **model_kwargs,
    )
    # SB3 seeds its VecEnv with the algorithm seed during construction.
    # Restore the separate card seed for the first reset in model.learn().
    vector_env = model.get_env()
    if vector_env is None:
        raise RuntimeError("DQN training requires its vector environment")
    vector_env.seed(engine_seed_value)
    model.learn(total_timesteps=transition_budget, callback=callback)
    actual_transitions = int(model.num_timesteps)
    metadata = {
        **_neural_runtime_record(model),
        "protocol_id": PROTOCOL_ID,
        "algorithm": "SB3-based action-masked DQN",
        "implementation": "Stable-Baselines3 DQN with minimal legality subclass",
        "mask_locations": (
            "warm-up/epsilon exploration; greedy selection; next-state TD maximum"
        ),
        "reward_definition": "round-terminal total net payout",
        "credit_assignment": "single common episodic reward stream",
        "gamma": gamma,
        "seed": seed,
        "engine_seed": engine_seed_value,
        "algorithm_seed": algorithm_seed_value,
        "observation_mode": "running_count" if observe_count else "hidden",
        "budget_unit": "agent decisions",
        "requested_budget": transition_budget,
        "transitions": actual_transitions,
        "episodes": int(env.completed_rounds),
        "decision_training_episodes": int(
            env.completed_rounds - env.auto_resolved_rounds
        ),
        "auto_resolved_training_rounds": int(env.auto_resolved_rounds),
        "budget_overshoot": actual_transitions - transition_budget,
        "training_illegal_action_count": int(env.illegal_action_count),
        "curve_checkpoint_interval": checkpoint_interval,
        "curve_eval_episodes": curve_eval_episodes,
        "curve_eval_wall_seconds": callback.curve_eval_wall_seconds,
        "checkpoint_save_wall_seconds": callback.checkpoint_save_wall_seconds,
        "rules": asdict(rules_obj),
        "engine_class": engine_cls.__name__,
        "engine_kwargs": dict(engine_kwargs or {}),
        "sb3_defaults_except": "gamma and legality masking",
        "learning_rate": _schedule_value(model.learning_rate),
        "buffer_size": int(model.buffer_size),
        "learning_starts": int(model.learning_starts),
        "batch_size": int(model.batch_size) if model.batch_size is not None else None,
        "train_freq": str(model.train_freq),
        "gradient_steps": int(model.gradient_steps),
        "target_update_interval": int(model.target_update_interval),
        "exploration_anneal_decisions": (
            exploration_anneal_decisions
            if exploration_anneal_decisions is not None
            else int(round(float(model.exploration_fraction) * transition_budget))
        ),
        "exploration_fraction": float(model.exploration_fraction),
        "exploration_initial_eps": float(model.exploration_initial_eps),
        "exploration_final_eps": float(model.exploration_final_eps),
    }
    return SB3BlackjackAgent(
        name="dqn",
        model=model,
        rules=rules_obj,
        metadata=metadata,
        training_history=callback.history,
        observe_count=observe_count,
    )


def train_maskable_ppo(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    algorithm_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    gamma: float = 1.0,  # Discount $\gamma=1$.
    device: str = "cpu",
    rollout_size: int = PPO_ROLLOUT_SIZE,
    checkpoint_interval: int = FROZEN_CURVE_INTERVAL,
    checkpoint_dir: str | None = None,
    curve_eval_episodes: int = FROZEN_CURVE_EVAL_EPISODES,
    verbose: int = 0,
) -> SB3BlackjackAgent:
    require_maskable_ppo()
    _configure_neural_runtime()
    rules_obj = rules or Rules(
        allow_surrender=False,
        allow_insurance=False,
    )
    validate_primary_rules(rules_obj)
    if not np.isclose(gamma, 1.0):
        raise ValueError("The study fixes gamma=1 for all six algorithms")
    if rollout_size <= 0:
        raise ValueError("rollout_size must be positive")
    _validate_curve_settings(checkpoint_interval, curve_eval_episodes)

    engine_seed_value = seed if engine_seed is None else engine_seed
    algorithm_seed_value = seed if algorithm_seed is None else algorithm_seed
    env = BlackjackGymEnv(
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        seed=engine_seed_value,
        observe_count=observe_count,
    )
    callback = _callback(
        agent_name="ppo",
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        training_env=env,
        seed=seed,
        checkpoint_interval=checkpoint_interval,
        checkpoint_dir=checkpoint_dir,
        curve_eval_episodes=curve_eval_episodes,
    )
    # SB3 stores actor $\pi(a|O;\theta)$ and critic $v(O;\psi)$.
    model = MaskablePPO(
        "MlpPolicy",
        env,
        gamma=gamma,
        n_steps=rollout_size,
        seed=algorithm_seed_value,
        device=device,
        verbose=verbose,
    )
    # Keep card dealing independent of SB3's actor/critic and sampling seed.
    vector_env = model.get_env()
    if vector_env is None:
        raise RuntimeError("PPO training requires its vector environment")
    vector_env.seed(engine_seed_value)
    model.learn(total_timesteps=transition_budget, callback=callback)
    actual_transitions = int(model.num_timesteps)
    metadata = {
        **_neural_runtime_record(model),
        "protocol_id": PROTOCOL_ID,
        "algorithm": "sb3-contrib MaskablePPO",
        "implementation": "sb3-contrib MaskablePPO",
        "reward_definition": "round-terminal total net payout",
        "credit_assignment": "single common episodic reward stream",
        "gamma": gamma,
        "seed": seed,
        "engine_seed": engine_seed_value,
        "algorithm_seed": algorithm_seed_value,
        "observation_mode": "running_count" if observe_count else "hidden",
        "budget_unit": "agent decisions",
        "requested_budget": transition_budget,
        "transitions": actual_transitions,
        "episodes": int(env.completed_rounds),
        "decision_training_episodes": int(
            env.completed_rounds - env.auto_resolved_rounds
        ),
        "auto_resolved_training_rounds": int(env.auto_resolved_rounds),
        "budget_overshoot": actual_transitions - transition_budget,
        "training_illegal_action_count": int(env.illegal_action_count),
        "curve_checkpoint_interval": checkpoint_interval,
        "curve_eval_episodes": curve_eval_episodes,
        "curve_eval_wall_seconds": callback.curve_eval_wall_seconds,
        "checkpoint_save_wall_seconds": callback.checkpoint_save_wall_seconds,
        "rules": asdict(rules_obj),
        "engine_class": engine_cls.__name__,
        "engine_kwargs": dict(engine_kwargs or {}),
        "sb3_defaults_except": (
            "gamma, legality masking, and n_steps=1600 for an exact "
            "200000-decision budget with complete default-size minibatches"
        ),
        "learning_rate": _schedule_value(model.learning_rate),
        "n_steps": int(model.n_steps),
        "batch_size": int(model.batch_size) if model.batch_size is not None else None,
        "n_epochs": int(model.n_epochs),
        "gae_lambda": float(model.gae_lambda),
        "clip_range": "SB3 default schedule",
    }
    return SB3BlackjackAgent(
        name="ppo",
        model=model,
        rules=rules_obj,
        metadata=metadata,
        training_history=callback.history,
        observe_count=observe_count,
    )
