"""Minimal legality adaptation of Stable-Baselines3 DQN.

SB3 supplies the policy network, optimizer, replay buffer, exploration
schedule, target-network updates, and all ordinary DQN defaults. This
subclass changes only the three places required by
state-dependent legal actions:

1. uniform warm-up / epsilon exploration;
2. greedy action selection;
3. the next-state maximum in the Bellman target.

The DQN update adapts Stable-Baselines3 code, Copyright (c) 2019 Antonin
Raffin, under the MIT license. The upstream notice is
retained in LICENSE.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from blackjack_rl.env import (
    N_ACTIONS,
    action_masks_from_observation,
)

try:
    import torch as th
    import torch.nn.functional as F
    from stable_baselines3 import DQN
    from stable_baselines3.common.noise import ActionNoise
except ImportError as exc:
    th = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DQN = None  # type: ignore[misc,assignment]
    ActionNoise = Any  # type: ignore[misc,assignment]
    _SB3_IMPORT_ERROR: ImportError | None = exc
else:
    _SB3_IMPORT_ERROR = None


def require_sb3() -> None:
    if _SB3_IMPORT_ERROR is not None:
        raise ImportError(
            "SB3-based DQN requires torch, gymnasium, and stable-baselines3; "
            "install the dependencies in requirements.txt"
        ) from _SB3_IMPORT_ERROR


def _validate_mask(q_values: np.ndarray, masks: np.ndarray) -> None:
    if q_values.shape != masks.shape:
        raise ValueError(
            f"q_values and masks must have equal shape; "
            f"got {q_values.shape} and {masks.shape}"
        )
    if q_values.ndim == 0 or q_values.shape[-1] != N_ACTIONS:
        raise ValueError(f"expected {N_ACTIONS} action values")
    if not np.isfinite(q_values).all():
        raise FloatingPointError("DQN action values must be finite before masking")
    if np.any(~np.any(masks, axis=-1)):
        raise ValueError("every nonterminal row must contain a legal action")


def masked_argmax_numpy(
    q_values: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    q = np.asarray(q_values, dtype=float)
    mask = np.asarray(masks, dtype=bool)
    _validate_mask(q, mask)
    return np.argmax(np.where(mask, q, -np.inf), axis=-1)


def masked_max_numpy(
    q_values: np.ndarray,
    masks: np.ndarray,
) -> np.ndarray:
    q = np.asarray(q_values, dtype=float)
    mask = np.asarray(masks, dtype=bool)
    _validate_mask(q, mask)
    return np.max(np.where(mask, q, -np.inf), axis=-1)


def sample_uniform_legal(
    observations: np.ndarray,
    rng: np.random.Generator,
    *,
    hit_split_aces: bool = False,
) -> np.ndarray:
    obs = np.asarray(observations, dtype=np.float32)
    single = obs.ndim == 1
    batch = obs.reshape(1, obs.shape[-1]) if single else obs
    masks = action_masks_from_observation(
        batch,
        hit_split_aces=hit_split_aces,
    )
    actions = np.asarray(
        [int(rng.choice(np.flatnonzero(mask))) for mask in masks],
        dtype=np.int64,
    )
    return actions[0] if single else actions


if DQN is not None:

    def _require_finite_tensor(values: th.Tensor, name: str) -> None:
        """Stop a failed fit before masking or optimization can conceal it."""
        if not bool(th.isfinite(values).all()):
            raise FloatingPointError(f"DQN {name} must be finite")

    class MaskedDQN(DQN):
        """SB3 DQN with legality enforced throughout acting and learning."""

        def __init__(
            self,
            *args: Any,
            hit_split_aces: bool = False,
            **kwargs: Any,
        ):
            self.hit_split_aces = bool(hit_split_aces)
            self._mask_rng = np.random.default_rng(kwargs.get("seed"))
            super().__init__(*args, **kwargs)

        def _masks(
            self,
            observations: np.ndarray,
            action_masks: np.ndarray | None = None,
        ) -> np.ndarray:
            obs = np.asarray(observations, dtype=np.float32)
            single = obs.ndim == 1
            batch = obs.reshape(1, obs.shape[-1]) if single else obs
            if action_masks is None:
                masks = action_masks_from_observation(
                    batch,
                    hit_split_aces=self.hit_split_aces,
                )
            else:
                masks = np.asarray(action_masks, dtype=bool)
                if masks.ndim == 1:
                    masks = masks.reshape(1, N_ACTIONS)
                if masks.shape[0] == 1 and batch.shape[0] > 1:
                    masks = np.repeat(masks, batch.shape[0], axis=0)
            if masks.shape != (batch.shape[0], N_ACTIONS):
                raise ValueError(
                    f"expected mask shape {(batch.shape[0], N_ACTIONS)}, "
                    f"got {masks.shape}"
                )
            if np.any(~np.any(masks, axis=1)):
                raise ValueError("prediction requires at least one legal action")
            return masks

        def predict(
            self,
            observation: np.ndarray | dict[str, np.ndarray],
            state: tuple[np.ndarray, ...] | None = None,
            episode_start: np.ndarray | None = None,
            deterministic: bool = False,
            action_masks: np.ndarray | None = None,
        ) -> tuple[np.ndarray, tuple[np.ndarray, ...] | None]:
            if isinstance(observation, dict):
                raise TypeError("The study uses a flat Box observation")
            obs = np.asarray(observation, dtype=np.float32)
            vectorized = self.policy.is_vectorized_observation(obs)
            masks = self._masks(obs, action_masks)

            if not deterministic and np.random.rand() < self.exploration_rate:
                actions = np.asarray(
                    [int(np.random.choice(np.flatnonzero(mask))) for mask in masks],
                    dtype=np.int64,
                )
            else:
                obs_tensor, _ = self.policy.obs_to_tensor(obs)
                with th.no_grad():
                    q_values = self.q_net(obs_tensor)
                    _require_finite_tensor(q_values, "predicted action values")
                    mask_tensor = th.as_tensor(
                        masks,
                        dtype=th.bool,
                        device=q_values.device,
                    )
                    actions = (
                        q_values.masked_fill(~mask_tensor, -th.inf)
                        .argmax(dim=1)
                        .cpu()
                        .numpy()
                    )

            if not vectorized:
                actions = actions.squeeze(axis=0)
            return actions, state

        def _sample_action(
            self,
            learning_starts: int,
            action_noise: ActionNoise | None = None,
            n_envs: int = 1,
        ) -> tuple[np.ndarray, np.ndarray]:
            del action_noise
            if self.num_timesteps < learning_starts:
                if self._last_obs is None:
                    raise RuntimeError("warm-up sampling requires the last observation")
                if isinstance(self._last_obs, dict):
                    raise TypeError("the study requires a flat observation array")
                unscaled_action = np.asarray(
                    sample_uniform_legal(
                        self._last_obs,
                        self._mask_rng,
                        hit_split_aces=self.hit_split_aces,
                    )
                ).reshape(n_envs)
            else:
                if self._last_obs is None:
                    raise RuntimeError("action sampling requires the last observation")
                unscaled_action, _ = self.predict(
                    self._last_obs,
                    deterministic=False,
                )
                unscaled_action = np.asarray(unscaled_action).reshape(n_envs)
            return unscaled_action, unscaled_action

        def train(self, gradient_steps: int, batch_size: int = 100) -> None:
            """Run the SB3 DQN update with a masked next-state maximum."""
            self.policy.set_training_mode(True)
            self._update_learning_rate(self.policy.optimizer)
            if self.replay_buffer is None:
                raise RuntimeError("DQN replay buffer was not initialized")
            losses = []
            for _ in range(gradient_steps):
                replay_data = self.replay_buffer.sample(
                    batch_size,
                    env=self._vec_normalize_env,
                )
                discounts = (
                    replay_data.discounts
                    if replay_data.discounts is not None
                    else self.gamma
                )
                with th.no_grad():
                    next_q_values = self.q_net_target(replay_data.next_observations)
                    _require_finite_tensor(next_q_values, "target-network action values")
                    next_obs_numpy = (
                        replay_data.next_observations.detach().cpu().numpy()
                    )
                    next_masks = action_masks_from_observation(
                        next_obs_numpy,
                        hit_split_aces=self.hit_split_aces,
                    )
                    next_mask_tensor = th.as_tensor(
                        next_masks,
                        dtype=th.bool,
                        device=next_q_values.device,
                    )
                    next_q_values = (
                        next_q_values.masked_fill(~next_mask_tensor, -th.inf)
                        .max(dim=1)
                        .values.reshape(-1, 1)
                    )
                    # Bellman target $Y_t$.
                    # A terminal transition uses the reward alone.
                    target_q_values = (
                        replay_data.rewards
                        + (1 - replay_data.dones) * discounts * next_q_values
                    )
                    _require_finite_tensor(target_q_values, "Bellman targets")

                # $Q(O,a;\theta)$.
                current_q_values = self.q_net(replay_data.observations)
                _require_finite_tensor(current_q_values, "current action values")
                current_q_values = th.gather(
                    current_q_values,
                    dim=1,
                    index=replay_data.actions.long(),
                )
                # $\mathcal{L}(\theta)$: Huber loss between $Q(O,a;\theta)$ and $Y_t$.
                loss = F.smooth_l1_loss(
                    current_q_values,
                    target_q_values,
                )
                _require_finite_tensor(loss, "loss")
                losses.append(float(loss.item()))
                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(
                    self.policy.parameters(),
                    self.max_grad_norm,
                    error_if_nonfinite=True,
                )
                self.policy.optimizer.step()

            self._n_updates += gradient_steps
            self.logger.record(
                "train/n_updates",
                self._n_updates,
                exclude="tensorboard",
            )
            self.logger.record("train/loss", np.mean(losses))


else:

    class MaskedDQN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any):
            require_sb3()
