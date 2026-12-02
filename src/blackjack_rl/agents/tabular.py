r"""Four in-house tabular agents under the common study objective.

All methods observe the same ten base features, with an optional
eleventh public count feature in the finite-shoe extension, select only
legal actions, use $\gamma=1$, and receive the same reward stream:

    $R_{t+1}=0$ before settlement.
    $R_T$ is the round-level total net payout.

Final tabular evaluation maximizes over legal entries with at least one
value update; observations without such an entry use the
recorded threshold fallback.
"""

# The q tables store the estimate $Q(O,a)$, not the true value $q_\pi$.
# cumulative_weights stores $C(O,a)$ for weighted off-policy MC.

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from random import Random
from typing import Any

import numpy as np

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.env import (
    N_ACTIONS,
    State,
    action_mask_from_snapshot,
    legal_action_ids_from_state,
    snapshot_to_state,
)
from blackjack_rl.experiments.conditions import PROTOCOL_ID, validate_primary_rules

StateAction = tuple[State, int]
QTable = dict[State, np.ndarray]
EpsilonSchedule = Callable[[int], float]
CurveCheckpointEvaluator = Callable[
    [int, int, Mapping[State, int]],
    Mapping[str, Any],
]


@dataclass
class TabularTrainingResult:
    q: QTable
    policy: dict[State, int]
    visit_counts: dict[StateAction, int]
    action_selection_counts: dict[StateAction, int]
    unresolved_states: set[State]
    unvisited_legal_actions: dict[State, list[int]]
    training_history: list[dict[str, Any]]
    metadata: dict[str, Any]


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_common(
    transition_budget: int,
    gamma: float,
    epsilon: float,
    rules: Rules,
) -> None:
    _positive_int(transition_budget, "transition_budget")
    if not np.isclose(gamma, 1.0):
        raise ValueError("The study fixes gamma=1 for all six algorithms")
    if not 0.0 <= epsilon <= 1.0:
        raise ValueError("epsilon must be in [0, 1]")
    validate_primary_rules(rules)


def _epsilon(
    round_index: int,
    default: float,
    schedule: EpsilonSchedule | None,
) -> float:
    value = float(schedule(round_index)) if schedule is not None else default
    if not 0.0 <= value <= 1.0:
        raise ValueError("epsilon schedule returned a value outside [0, 1]")
    return value


def _legal_ids(snapshot: dict[str, object]) -> list[int]:
    return [int(index) for index in np.flatnonzero(action_mask_from_snapshot(snapshot))]


def _epsilon_greedy_action(
    q: Mapping[State, np.ndarray],
    state: State,
    legal_ids: list[int],
    epsilon: float,
    rng: Random,
) -> int:
    if not legal_ids:
        raise ValueError("legal_ids must not be empty")
    if rng.random() < epsilon:
        return int(rng.choice(legal_ids))
    best = max(float(q[state][action_id]) for action_id in legal_ids)
    ties = [
        action_id
        for action_id in legal_ids
        if np.isclose(float(q[state][action_id]), best)
    ]
    return int(rng.choice(ties))


def _deterministic_greedy_action(
    q: Mapping[State, np.ndarray],
    state: State,
    legal_ids: list[int],
) -> int:
    best = max(float(q[state][action_id]) for action_id in legal_ids)
    return min(
        action_id
        for action_id in legal_ids
        if np.isclose(float(q[state][action_id]), best)
    )


def _behavior_action(
    q: Mapping[State, np.ndarray],
    state: State,
    legal_ids: list[int],
    epsilon: float,
    rng: Random,
) -> tuple[int, float]:
    target = _deterministic_greedy_action(q, state, legal_ids)
    probabilities = {
        action_id: epsilon / len(legal_ids)
        + ((1.0 - epsilon) if action_id == target else 0.0)
        for action_id in legal_ids
    }
    draw = rng.random()
    cumulative = 0.0
    selected = legal_ids[-1]
    for action_id in legal_ids:
        cumulative += probabilities[action_id]
        if draw < cumulative:
            selected = action_id
            break
    return int(selected), float(probabilities[selected])


def _step(engine: BlackjackEngine, action_id: int) -> dict[str, Any]:
    from blackjack_rl.env import ID_TO_ACTION

    return engine.step(ID_TO_ACTION[action_id])  # type: ignore[return-value]


def _new_engine(
    engine_cls: type[BlackjackEngine],
    rules: Rules,
    seed: int,
    engine_kwargs: dict[str, object] | None,
) -> BlackjackEngine:
    return engine_cls(
        rules=rules,
        seed=seed,
        **dict(engine_kwargs or {}),
    )


def _round_return(snapshot: Mapping[str, Any]) -> float:
    result = snapshot.get("result")
    if result is None:
        raise RuntimeError("settled round does not contain a result")
    return float(result["total_payout"])


def _final_policy(
    q: Mapping[State, np.ndarray],
    visit_counts: Mapping[StateAction, int],
    rules: Rules,
) -> tuple[dict[State, int], set[State], dict[State, list[int]]]:
    policy: dict[State, int] = {}
    unresolved: set[State] = set()
    unvisited: dict[State, list[int]] = {}
    for state, values in q.items():
        legal = legal_action_ids_from_state(
            state,
            hit_split_aces=rules.hit_split_aces,
        )
        visited = [
            action_id
            for action_id in legal
            if visit_counts.get((state, action_id), 0) > 0
        ]
        missing = [action_id for action_id in legal if action_id not in visited]
        if missing:
            unvisited[state] = missing
        if not visited:
            unresolved.add(state)
            continue
        best = max(float(values[action_id]) for action_id in visited)
        policy[state] = min(
            action_id
            for action_id in visited
            if np.isclose(float(values[action_id]), best)
        )
    return policy, unresolved, unvisited


def _history_row(
    *,
    checkpoint_decisions: int,
    actual_training_decisions: int,
    completed_rounds: int,
    auto_resolved_rounds: int,
    epsilon: float,
    observed_states: int,
) -> dict[str, float | int]:
    return {
        "checkpoint_decisions": checkpoint_decisions,
        "actual_training_decisions": actual_training_decisions,
        "checkpoint_overshoot": (actual_training_decisions - checkpoint_decisions),
        "completed_training_rounds": completed_rounds,
        "decision_training_rounds": (completed_rounds - auto_resolved_rounds),
        "auto_resolved_training_rounds": auto_resolved_rounds,
        "training_epsilon": epsilon,
        "observed_states": observed_states,
    }


def _record_due_checkpoints(
    *,
    history: list[dict[str, Any]],
    next_checkpoint: int,
    checkpoint_interval: int,
    transitions: int,
    completed_rounds: int,
    auto_resolved_rounds: int,
    epsilon: float,
    q: Mapping[State, np.ndarray],
    visit_counts: Mapping[StateAction, int],
    rules: Rules,
    checkpoint_evaluator: CurveCheckpointEvaluator | None,
) -> int:
    while next_checkpoint <= transitions:
        row: dict[str, Any] = _history_row(
            checkpoint_decisions=next_checkpoint,
            actual_training_decisions=transitions,
            completed_rounds=completed_rounds,
            auto_resolved_rounds=auto_resolved_rounds,
            epsilon=epsilon,
            observed_states=len(q),
        )
        if checkpoint_evaluator is not None:
            policy, _unresolved, _unvisited = _final_policy(
                q,
                visit_counts,
                rules,
            )
            row.update(
                checkpoint_evaluator(
                    next_checkpoint,
                    transitions,
                    dict(policy),
                )
            )
        history.append(row)
        next_checkpoint += checkpoint_interval
    return next_checkpoint


def _metadata(
    *,
    algorithm: str,
    transition_budget: int,
    transitions: int,
    completed_rounds: int,
    auto_resolved_rounds: int,
    seed: int,
    engine_seed: int,
    exploration_seed: int,
    observe_count: bool,
    gamma: float,
    epsilon: float,
    checkpoint_interval: int,
    rules: Rules,
    engine_cls: type[BlackjackEngine],
    engine_kwargs: dict[str, object] | None,
    q: Mapping[State, np.ndarray],
    policy: Mapping[State, int],
    unresolved: Iterable[State],
    unvisited: Mapping[State, list[int]],
    **algorithm_fields: object,
) -> dict[str, Any]:
    return {
        "protocol_id": PROTOCOL_ID,
        "algorithm": algorithm,
        "implementation": "in-house tabular",
        "reward_definition": "round-terminal total net payout",
        "credit_assignment": "single common episodic reward stream",
        "gamma": gamma,
        "epsilon": epsilon,
        "seed": seed,
        "engine_seed": engine_seed,
        "exploration_seed": exploration_seed,
        "observation_mode": "running_count" if observe_count else "hidden",
        "budget_unit": "agent decisions",
        "requested_budget": transition_budget,
        "transitions": transitions,
        "episodes": completed_rounds,
        "decision_training_episodes": (completed_rounds - auto_resolved_rounds),
        "auto_resolved_training_rounds": auto_resolved_rounds,
        "budget_overshoot": transitions - transition_budget,
        "training_illegal_action_count": 0,
        "checkpoint_interval": checkpoint_interval,
        "rules": asdict(rules),
        "engine_class": engine_cls.__name__,
        "engine_kwargs": dict(engine_kwargs or {}),
        "observed_states": len(q),
        "resolved_policy_states": len(policy),
        "unresolved_policy_states": len(set(unresolved)),
        "states_with_unvisited_legal_actions": len(unvisited),
        **algorithm_fields,
    }


def train_first_visit_mc(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    exploration_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    # Discount $\gamma$; distinct from the primary statistic $\varGamma$.
    gamma: float = 1.0,
    epsilon: float = 0.1,  # Exploration probability $\epsilon$.
    epsilon_schedule: EpsilonSchedule | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_evaluator: CurveCheckpointEvaluator | None = None,
) -> TabularTrainingResult:
    rules_obj = rules or Rules(
        allow_surrender=False,
        allow_insurance=False,
    )
    _validate_common(transition_budget, gamma, epsilon, rules_obj)
    interval = checkpoint_interval or max(1, transition_budget // 20)
    _positive_int(interval, "checkpoint_interval")

    engine_seed_value = seed if engine_seed is None else engine_seed
    exploration_seed_value = seed if exploration_seed is None else exploration_seed
    engine = _new_engine(engine_cls, rules_obj, engine_seed_value, engine_kwargs)
    rng = Random(exploration_seed_value)
    # $Q(O,a)$.
    q: dict[State, np.ndarray] = defaultdict(lambda: np.zeros(N_ACTIONS, dtype=float))
    returns_sum: dict[StateAction, float] = defaultdict(float)
    # $N(O,a)$: value-update count.
    visit_counts: dict[StateAction, int] = defaultdict(int)
    selection_counts: dict[StateAction, int] = defaultdict(int)
    history: list[dict[str, Any]] = []
    transitions = 0
    rounds = 0
    auto_resolved_rounds = 0
    next_checkpoint = interval

    while transitions < transition_budget:
        epsilon_now = _epsilon(rounds, epsilon, epsilon_schedule)
        snap = engine.new_round(1)
        trajectory: list[tuple[State, int, float]] = []
        while not bool(snap["round_over"]):
            state = snapshot_to_state(snap, observe_count=observe_count)
            legal = _legal_ids(snap)
            action = _epsilon_greedy_action(q, state, legal, epsilon_now, rng)
            selection_counts[(state, action)] += 1
            snap = _step(engine, action)
            transitions += 1
            reward = _round_return(snap) if bool(snap["round_over"]) else 0.0
            trajectory.append((state, action, reward))

        rounds += 1
        if not trajectory:
            auto_resolved_rounds += 1

        # $G_t$ for each decision $t$.
        returns = [0.0] * len(trajectory)
        value = 0.0
        for index in range(len(trajectory) - 1, -1, -1):
            value = trajectory[index][2] + gamma * value
            returns[index] = value
        seen: set[StateAction] = set()
        for (state, action, _reward), value in zip(
            trajectory,
            returns,
            strict=True,
        ):
            key = (state, action)
            if key in seen:
                continue
            seen.add(key)
            returns_sum[key] += value
            visit_counts[key] += 1
            q[state][action] = returns_sum[key] / visit_counts[key]

        next_checkpoint = _record_due_checkpoints(
            history=history,
            next_checkpoint=next_checkpoint,
            checkpoint_interval=interval,
            transitions=transitions,
            completed_rounds=rounds,
            auto_resolved_rounds=auto_resolved_rounds,
            epsilon=epsilon_now,
            q=q,
            visit_counts=visit_counts,
            rules=rules_obj,
            checkpoint_evaluator=checkpoint_evaluator,
        )

    q_out = {state: values.copy() for state, values in q.items()}
    visits_out = dict(visit_counts)
    policy, unresolved, unvisited = _final_policy(q_out, visits_out, rules_obj)
    metadata = _metadata(
        algorithm="first-visit on-policy Monte Carlo control",
        transition_budget=transition_budget,
        transitions=transitions,
        completed_rounds=rounds,
        auto_resolved_rounds=auto_resolved_rounds,
        seed=seed,
        engine_seed=engine_seed_value,
        exploration_seed=exploration_seed_value,
        observe_count=observe_count,
        gamma=gamma,
        epsilon=epsilon,
        checkpoint_interval=interval,
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        q=q_out,
        policy=policy,
        unresolved=unresolved,
        unvisited=unvisited,
        update_rule="sample-average first-visit return",
    )
    return TabularTrainingResult(
        q=q_out,
        policy=policy,
        visit_counts=visits_out,
        action_selection_counts=dict(selection_counts),
        unresolved_states=unresolved,
        unvisited_legal_actions=unvisited,
        training_history=history,
        metadata=metadata,
    )


def train_off_policy_mc(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    exploration_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    # Discount $\gamma$; distinct from the primary statistic $\varGamma$.
    gamma: float = 1.0,
    epsilon: float = 0.1,  # Exploration probability $\epsilon$.
    checkpoint_interval: int | None = None,
    checkpoint_evaluator: CurveCheckpointEvaluator | None = None,
) -> TabularTrainingResult:
    rules_obj = rules or Rules(
        allow_surrender=False,
        allow_insurance=False,
    )
    _validate_common(transition_budget, gamma, epsilon, rules_obj)
    interval = checkpoint_interval or max(1, transition_budget // 20)
    _positive_int(interval, "checkpoint_interval")

    engine_seed_value = seed if engine_seed is None else engine_seed
    exploration_seed_value = seed if exploration_seed is None else exploration_seed
    engine = _new_engine(engine_cls, rules_obj, engine_seed_value, engine_kwargs)
    rng = Random(exploration_seed_value)
    # $Q(O,a)$.
    q: dict[State, np.ndarray] = defaultdict(lambda: np.zeros(N_ACTIONS, dtype=float))
    # $C(O,a)$.
    cumulative_weights: dict[StateAction, float] = defaultdict(float)
    # $N(O,a)$: value-update count.
    visit_counts: dict[StateAction, int] = defaultdict(int)
    selection_counts: dict[StateAction, int] = defaultdict(int)
    history: list[dict[str, Any]] = []
    transitions = 0
    rounds = 0
    auto_resolved_rounds = 0
    next_checkpoint = interval

    while transitions < transition_budget:
        snap = engine.new_round(1)
        trajectory: list[tuple[State, int, float, float, list[int]]] = []
        while not bool(snap["round_over"]):
            state = snapshot_to_state(snap, observe_count=observe_count)
            legal = _legal_ids(snap)
            action, behavior_probability = _behavior_action(
                q,
                state,
                legal,
                epsilon,
                rng,
            )
            selection_counts[(state, action)] += 1
            snap = _step(engine, action)
            transitions += 1
            reward = _round_return(snap) if bool(snap["round_over"]) else 0.0
            trajectory.append((state, action, reward, behavior_probability, legal))

        rounds += 1
        if not trajectory:
            auto_resolved_rounds += 1

        # $W$: cumulative importance-sampling weight.
        importance_weight = 1.0
        # $G_t$: return from the current trajectory decision.
        return_value = 0.0
        for state, action, reward, behavior_probability, legal in reversed(trajectory):
            return_value = reward + gamma * return_value
            key = (state, action)
            cumulative_weights[key] += importance_weight
            visit_counts[key] += 1
            q[state][action] += (
                importance_weight
                / cumulative_weights[key]
                * (return_value - q[state][action])
            )
            target_action = _deterministic_greedy_action(q, state, legal)
            if action != target_action:
                break
            importance_weight /= behavior_probability

        next_checkpoint = _record_due_checkpoints(
            history=history,
            next_checkpoint=next_checkpoint,
            checkpoint_interval=interval,
            transitions=transitions,
            completed_rounds=rounds,
            auto_resolved_rounds=auto_resolved_rounds,
            epsilon=epsilon,
            q=q,
            visit_counts=visit_counts,
            rules=rules_obj,
            checkpoint_evaluator=checkpoint_evaluator,
        )

    q_out = {state: values.copy() for state, values in q.items()}
    visits_out = dict(visit_counts)
    policy, unresolved, unvisited = _final_policy(q_out, visits_out, rules_obj)
    metadata = _metadata(
        algorithm="weighted-importance-sampling off-policy Monte Carlo control",
        transition_budget=transition_budget,
        transitions=transitions,
        completed_rounds=rounds,
        auto_resolved_rounds=auto_resolved_rounds,
        seed=seed,
        engine_seed=engine_seed_value,
        exploration_seed=exploration_seed_value,
        observe_count=observe_count,
        gamma=gamma,
        epsilon=epsilon,
        checkpoint_interval=interval,
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        q=q_out,
        policy=policy,
        unresolved=unresolved,
        unvisited=unvisited,
        behavior_policy="epsilon-soft around deterministic greedy target",
    )
    return TabularTrainingResult(
        q=q_out,
        policy=policy,
        visit_counts=visits_out,
        action_selection_counts=dict(selection_counts),
        unresolved_states=unresolved,
        unvisited_legal_actions=unvisited,
        training_history=history,
        metadata=metadata,
    )


def _train_td(
    *,
    algorithm: str,
    transition_budget: int,
    seed: int,
    engine_seed: int | None,
    exploration_seed: int | None,
    observe_count: bool,
    rules: Rules | None,
    engine_cls: type[BlackjackEngine],
    engine_kwargs: dict[str, object] | None,
    gamma: float,
    alpha: float,
    epsilon: float,
    epsilon_schedule: EpsilonSchedule | None,
    checkpoint_interval: int | None,
    checkpoint_evaluator: CurveCheckpointEvaluator | None,
) -> TabularTrainingResult:
    if algorithm not in {"sarsa", "q_learning"}:
        raise ValueError("algorithm must be 'sarsa' or 'q_learning'")
    rules_obj = rules or Rules(
        allow_surrender=False,
        allow_insurance=False,
    )
    _validate_common(transition_budget, gamma, epsilon, rules_obj)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    interval = checkpoint_interval or max(1, transition_budget // 20)
    _positive_int(interval, "checkpoint_interval")

    engine_seed_value = seed if engine_seed is None else engine_seed
    exploration_seed_value = seed if exploration_seed is None else exploration_seed
    engine = _new_engine(engine_cls, rules_obj, engine_seed_value, engine_kwargs)
    rng = Random(exploration_seed_value)
    # $Q(O,a)$.
    q: dict[State, np.ndarray] = defaultdict(lambda: np.zeros(N_ACTIONS, dtype=float))
    # $N(O,a)$: value-update count.
    visit_counts: dict[StateAction, int] = defaultdict(int)
    selection_counts: dict[StateAction, int] = defaultdict(int)
    history: list[dict[str, Any]] = []
    transitions = 0
    rounds = 0
    auto_resolved_rounds = 0
    next_checkpoint = interval

    while transitions < transition_budget:
        epsilon_now = _epsilon(rounds, epsilon, epsilon_schedule)
        snap = engine.new_round(1)
        preselected: int | None = None
        round_decisions = 0
        while not bool(snap["round_over"]):
            state = snapshot_to_state(snap, observe_count=observe_count)
            legal = _legal_ids(snap)
            action = (
                preselected
                if preselected is not None
                else _epsilon_greedy_action(q, state, legal, epsilon_now, rng)
            )
            preselected = None
            if action not in legal:
                raise RuntimeError("preselected SARSA action became illegal")
            selection_counts[(state, action)] += 1

            next_snap = _step(engine, action)
            transitions += 1
            round_decisions += 1
            terminated = bool(next_snap["round_over"])
            reward = _round_return(next_snap) if terminated else 0.0
            # Start with reward $R_{t+1}$.
            # Add the discounted successor value below only for a nonterminal transition.
            target = reward
            if not terminated:
                next_state = snapshot_to_state(
                    next_snap,
                    observe_count=observe_count,
                )
                next_legal = _legal_ids(next_snap)
                if algorithm == "sarsa":
                    next_action = _epsilon_greedy_action(
                        q,
                        next_state,
                        next_legal,
                        epsilon_now,
                        rng,
                    )
                    preselected = next_action
                    target += gamma * float(q[next_state][next_action])
                else:
                    target += gamma * max(
                        float(q[next_state][next_action]) for next_action in next_legal
                    )

            q[state][action] += alpha * (target - q[state][action])
            visit_counts[(state, action)] += 1
            snap = next_snap

        rounds += 1
        if round_decisions == 0:
            auto_resolved_rounds += 1
        next_checkpoint = _record_due_checkpoints(
            history=history,
            next_checkpoint=next_checkpoint,
            checkpoint_interval=interval,
            transitions=transitions,
            completed_rounds=rounds,
            auto_resolved_rounds=auto_resolved_rounds,
            epsilon=epsilon_now,
            q=q,
            visit_counts=visit_counts,
            rules=rules_obj,
            checkpoint_evaluator=checkpoint_evaluator,
        )

    q_out = {state: values.copy() for state, values in q.items()}
    visits_out = dict(visit_counts)
    policy, unresolved, unvisited = _final_policy(q_out, visits_out, rules_obj)
    algorithm_label = (
        "on-policy one-step SARSA control"
        if algorithm == "sarsa"
        else "off-policy one-step Q-learning control"
    )
    metadata = _metadata(
        algorithm=algorithm_label,
        transition_budget=transition_budget,
        transitions=transitions,
        completed_rounds=rounds,
        auto_resolved_rounds=auto_resolved_rounds,
        seed=seed,
        engine_seed=engine_seed_value,
        exploration_seed=exploration_seed_value,
        observe_count=observe_count,
        gamma=gamma,
        epsilon=epsilon,
        checkpoint_interval=interval,
        rules=rules_obj,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        q=q_out,
        policy=policy,
        unresolved=unresolved,
        unvisited=unvisited,
        alpha=alpha,
        epsilon_schedule=(
            getattr(epsilon_schedule, "__name__", type(epsilon_schedule).__name__)
            if epsilon_schedule is not None
            else "constant"
        ),
    )
    return TabularTrainingResult(
        q=q_out,
        policy=policy,
        visit_counts=visits_out,
        action_selection_counts=dict(selection_counts),
        unresolved_states=unresolved,
        unvisited_legal_actions=unvisited,
        training_history=history,
        metadata=metadata,
    )


def train_sarsa(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    exploration_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    # Discount $\gamma$; distinct from the primary statistic $\varGamma$.
    gamma: float = 1.0,
    alpha: float = 0.1,  # TD step size $\alpha$.
    epsilon: float = 0.1,  # Exploration probability $\epsilon$.
    epsilon_schedule: EpsilonSchedule | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_evaluator: CurveCheckpointEvaluator | None = None,
) -> TabularTrainingResult:
    return _train_td(
        algorithm="sarsa",
        transition_budget=transition_budget,
        seed=seed,
        engine_seed=engine_seed,
        exploration_seed=exploration_seed,
        observe_count=observe_count,
        rules=rules,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        epsilon_schedule=epsilon_schedule,
        checkpoint_interval=checkpoint_interval,
        checkpoint_evaluator=checkpoint_evaluator,
    )


def train_q_learning(
    *,
    transition_budget: int = 200_000,
    seed: int = 17,
    engine_seed: int | None = None,
    exploration_seed: int | None = None,
    observe_count: bool = False,
    rules: Rules | None = None,
    engine_cls: type[BlackjackEngine] = BlackjackEngine,
    engine_kwargs: dict[str, object] | None = None,
    # Discount $\gamma$; distinct from the primary statistic $\varGamma$.
    gamma: float = 1.0,
    alpha: float = 0.1,  # TD step size $\alpha$.
    epsilon: float = 0.1,  # Exploration probability $\epsilon$.
    epsilon_schedule: EpsilonSchedule | None = None,
    checkpoint_interval: int | None = None,
    checkpoint_evaluator: CurveCheckpointEvaluator | None = None,
) -> TabularTrainingResult:
    return _train_td(
        algorithm="q_learning",
        transition_budget=transition_budget,
        seed=seed,
        engine_seed=engine_seed,
        exploration_seed=exploration_seed,
        observe_count=observe_count,
        rules=rules,
        engine_cls=engine_cls,
        engine_kwargs=engine_kwargs,
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        epsilon_schedule=epsilon_schedule,
        checkpoint_interval=checkpoint_interval,
        checkpoint_evaluator=checkpoint_evaluator,
    )
