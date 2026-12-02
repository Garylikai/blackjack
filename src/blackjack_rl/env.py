"""Gymnasium interface and shared state encoding for the study.

The three primary conditions use one fixed four-output action head:

    0 Stand, 1 Hit, 2 Double, 3 Split.

Rules determine which outputs are legal at each decision. Rewards are
zero at all intermediate decisions and equal the round-level total net
payout on the single terminal transition.
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.experiments.conditions import (
    validate_primary_rules,
)

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    gym = None  # type: ignore[assignment]
    spaces = None  # type: ignore[assignment]


ACTIONS = ("stand", "hit", "double", "split")
ACTION_IDS = {name: index for index, name in enumerate(ACTIONS)}
ID_TO_ACTION = {index: name for name, index in ACTION_IDS.items()}
N_ACTIONS = len(ACTIONS)
BASE_OBS_DIM = 10
COUNT_OBS_DIM = 11
# Observation layout shared by tabular and deep agents.
TOTAL_INDEX = 0
DEALER_INDEX = 1
SOFT_INDEX = 2
CAN_DOUBLE_INDEX = 3
CAN_SPLIT_INDEX = 4
CAN_SURRENDER_INDEX = 5
INSURANCE_INDEX = 6
SPLIT_ACES_INDEX = 7
TWO_CARD_INDEX = 8
RAISED_BET_INDEX = 9

Snapshot = dict[str, Any]
# Discrete encoding of observation $O_t$, not full state $X_t$.
State = tuple[int, ...]
EngineType = type[BlackjackEngine]


def as_snapshot(value: dict[str, object]) -> Snapshot:
    return cast(Snapshot, value)


def encode_snapshot(
    snapshot: dict[str, object],
    *,
    observe_count: bool = False,
) -> np.ndarray:
    """Encode a live snapshot, optionally adding the five-level count feature."""
    snap = as_snapshot(snapshot)
    if bool(snap["round_over"]):
        size = COUNT_OBS_DIM if observe_count else BASE_OBS_DIM
        return np.zeros(size, dtype=np.float32)

    hand = snap["hands"][int(snap["active_index"])]
    legal = set(snap["available_actions"])
    # Neural encoding of $O_t=\phi_0(X_t)$, or $\phi_1(X_t)$ with the count.
    values = [
        float(hand["total"]) / 31.0,
        float(snap["dealer_upcard_value"]) / 10.0,
        float(bool(hand["soft"])),
        float("double" in legal),
        float("split" in legal),
        float("surrender" in legal),
        float(bool(snap["insurance_available"])),
        float(bool(hand["split_from_aces"])),
        float(len(hand["cards"]) == 2),
        float(float(hand["bet"]) > 1.0),
    ]
    if observe_count:
        if "count_bucket" not in snap:
            raise ValueError(
                "running-count observations require a finite-shoe snapshot"
            )
        bucket = int(snap["count_bucket"])
        if bucket not in range(5):
            raise ValueError("count_bucket must be an integer from 0 through 4")
        # The same ordered five-level feature is supplied to every algorithm.
        values.append((bucket - 2.0) / 2.0)
    return np.asarray(values, dtype=np.float32)


def snapshot_to_state(
    snapshot: dict[str, object],
    *,
    observe_count: bool = False,
) -> State:
    """Return the discrete state used by the four tabular methods."""
    snap = as_snapshot(snapshot)
    if bool(snap["round_over"]):
        raise ValueError("terminal snapshots do not have a tabular state")

    hand = snap["hands"][int(snap["active_index"])]
    legal = set(snap["available_actions"])
    state = (
        int(hand["total"]),
        int(snap["dealer_upcard_value"]),
        int(bool(hand["soft"])),
        int("double" in legal),
        int("split" in legal),
        int("surrender" in legal),
        int(bool(snap["insurance_available"])),
        int(bool(hand["split_from_aces"])),
        int(len(hand["cards"]) == 2),
        int(float(hand["bet"]) > 1.0),
    )
    if not observe_count:
        return state
    if "count_bucket" not in snap:
        raise ValueError("running-count state requires a finite-shoe snapshot")
    bucket = int(snap["count_bucket"])
    if bucket not in range(5):
        raise ValueError("count_bucket must be an integer from 0 through 4")
    return (*state, bucket)


def action_mask_from_snapshot(snapshot: dict[str, object]) -> np.ndarray:
    """Return True exactly for currently executable primary actions."""
    snap = as_snapshot(snapshot)
    mask = np.zeros(N_ACTIONS, dtype=bool)
    if bool(snap["round_over"]):
        return mask
    if bool(snap["insurance_available"]):
        raise RuntimeError("insurance appeared in a formal study condition")
    legal = set(snap["available_actions"])
    for action_id, action in ID_TO_ACTION.items():
        mask[action_id] = action in legal
    if not bool(np.any(mask)):
        raise RuntimeError("live round has no legal primary action")
    return mask


def action_masks_from_observation(
    observations: np.ndarray,
    *,
    hit_split_aces: bool = False,
) -> np.ndarray:
    """Reconstruct legal masks for replayed observations.

    This is the key property that lets masked DQN retain SB3's ordinary
    replay buffer: the legality flags required for the next-state
    Bellman maximum are already stored inside each observation.
    """
    obs = np.asarray(observations, dtype=np.float32)
    if obs.shape[-1] not in {BASE_OBS_DIM, COUNT_OBS_DIM}:
        raise ValueError(
            f"expected final observation dimension 10 or 11, got {obs.shape}"
        )

    mask = np.zeros((*obs.shape[:-1], N_ACTIONS), dtype=bool)
    mask[..., ACTION_IDS["stand"]] = True
    split_aces = obs[..., SPLIT_ACES_INDEX] > 0.5
    mask[..., ACTION_IDS["hit"]] = ~split_aces | bool(hit_split_aces)
    mask[..., ACTION_IDS["double"]] = obs[..., CAN_DOUBLE_INDEX] > 0.5
    mask[..., ACTION_IDS["split"]] = obs[..., CAN_SPLIT_INDEX] > 0.5
    return mask


def legal_action_ids_from_state(
    state: State,
    *,
    hit_split_aces: bool = False,
) -> list[int]:
    legal = [ACTION_IDS["stand"]]
    if not (bool(state[SPLIT_ACES_INDEX]) and not hit_split_aces):
        legal.append(ACTION_IDS["hit"])
    if bool(state[CAN_DOUBLE_INDEX]):
        legal.append(ACTION_IDS["double"])
    if bool(state[CAN_SPLIT_INDEX]):
        legal.append(ACTION_IDS["split"])
    return legal


if gym is not None:

    class BlackjackGymEnv(gym.Env):
        """One Gymnasium episode per decision-containing blackjack round."""

        metadata = {"render_modes": ["ansi"], "render_fps": 1}

        def __init__(
            self,
            *,
            rules: Rules,
            engine_cls: EngineType = BlackjackEngine,
            engine_kwargs: dict[str, object] | None = None,
            seed: int | None = None,
            observe_count: bool = False,
            render_mode: str | None = None,
        ):
            super().__init__()
            validate_primary_rules(rules)
            self.rules = rules
            self.engine_cls = engine_cls
            self.engine_kwargs = dict(engine_kwargs or {})
            self.initial_seed = seed
            self.observe_count = bool(observe_count)
            if self.observe_count and engine_cls is BlackjackEngine:
                raise ValueError("running-count observations require FiniteDeckEngine")
            self.render_mode = render_mode
            self.action_space = spaces.Discrete(N_ACTIONS)
            observation_dim = COUNT_OBS_DIM if self.observe_count else BASE_OBS_DIM
            low = np.zeros(observation_dim, dtype=np.float32)
            high = np.ones(observation_dim, dtype=np.float32)
            if self.observe_count:
                low[-1] = -1.0
            self.observation_space = spaces.Box(
                low=low,
                high=high,
                shape=(observation_dim,),
                dtype=np.float32,
            )
            self.engine = self._new_engine(seed)
            self._snapshot: Snapshot | None = None
            self.decision_count = 0
            self.completed_rounds = 0
            self.auto_resolved_rounds = 0
            self.illegal_action_count = 0

        def _new_engine(self, seed: int | None) -> BlackjackEngine:
            return self.engine_cls(
                rules=self.rules,
                seed=seed,
                **self.engine_kwargs,
            )

        def reset(
            self,
            *,
            seed: int | None = None,
            options: dict[str, object] | None = None,
        ) -> tuple[np.ndarray, dict[str, object]]:
            super().reset(seed=seed)
            if seed is not None:
                self.engine = self._new_engine(seed)

            deal_options = dict(options or {})
            skipped_rounds = 0
            skipped_payout = 0.0
            while True:
                self._snapshot = as_snapshot(
                    self.engine.new_round(1, **deal_options)  # type: ignore[arg-type]
                )
                deal_options = {}
                if not bool(self._snapshot["round_over"]):
                    break
                result = self._snapshot["result"]
                skipped_rounds += 1
                skipped_payout += float(result["total_payout"])
                self.completed_rounds += 1
                self.auto_resolved_rounds += 1
                if options:
                    raise ValueError(
                        "scripted reset auto-resolved before an agent decision"
                    )

            info: dict[str, object] = {
                "action_mask": self.action_masks(),
                "auto_resolved_rounds": skipped_rounds,
                "auto_resolved_total_payout": skipped_payout,
            }
            return encode_snapshot(
                self._snapshot,
                observe_count=self.observe_count,
            ), info

        def step(
            self,
            action: int,
        ) -> tuple[np.ndarray, float, bool, bool, dict[str, object]]:
            if self._snapshot is None:
                raise RuntimeError("reset() must be called before step()")
            action_id = int(action)
            if action_id < 0 or action_id >= N_ACTIONS:
                self.illegal_action_count += 1
                raise ValueError(f"action id {action_id} is outside Discrete(4)")

            current_mask = self.action_masks()
            if not bool(current_mask[action_id]):
                self.illegal_action_count += 1
                legal = [ID_TO_ACTION[index] for index in np.flatnonzero(current_mask)]
                raise ValueError(
                    f"illegal action {ID_TO_ACTION[action_id]!r}; legal={legal}"
                )

            self._snapshot = as_snapshot(self.engine.step(ID_TO_ACTION[action_id]))
            self.decision_count += 1
            terminated = bool(self._snapshot["round_over"])
            reward = 0.0
            info: dict[str, object] = {
                "selected_action": ID_TO_ACTION[action_id],
                "illegal_action_count": self.illegal_action_count,
            }
            if terminated:
                result = self._snapshot["result"]
                reward = float(result["total_payout"])
                self.completed_rounds += 1
                info.update(
                    {
                        "round_return": reward,
                        "result": result,
                        "action_mask": np.zeros(N_ACTIONS, dtype=bool),
                    }
                )
            else:
                info["action_mask"] = self.action_masks()

            return (
                encode_snapshot(
                    self._snapshot,
                    observe_count=self.observe_count,
                ),
                reward,
                terminated,
                False,
                info,
            )

        def action_masks(self) -> np.ndarray:
            if self._snapshot is None:
                raise RuntimeError("reset() must be called before action_masks()")
            return action_mask_from_snapshot(self._snapshot)

        def render(self) -> str | None:
            if self.render_mode != "ansi":
                return None
            if self._snapshot is None:
                return "<BlackjackGymEnv: not reset>"
            return str(self._snapshot)


else:

    class BlackjackGymEnv:  # type: ignore[no-redef]
        def __init__(self, *args: object, **kwargs: object):
            raise ImportError(
                "BlackjackGymEnv requires gymnasium; install requirements.txt"
            )


