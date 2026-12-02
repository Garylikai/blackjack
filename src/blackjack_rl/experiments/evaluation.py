"""Common round-level evaluation for learned and reference policies."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from math import isclose, isfinite, sqrt
from random import Random
from typing import Any, Protocol

import numpy as np

from blackjack_rl.agents.tabular import TabularTrainingResult
from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.env import (
    ACTION_IDS,
    ACTIONS,
    ID_TO_ACTION,
    N_ACTIONS,
    action_mask_from_snapshot,
    snapshot_to_state,
)
from blackjack_rl.experiments.reference import (
    PolicyFn,
    basic_strategy_6deck_s17_policy,
    basic_strategy_infinite_s17_policy,
    basic_strategy_policy_for_deck,
    threshold_17_policy,
)
from blackjack_rl.experiments.seeding import derive_seed

try:
    from scipy.stats import t as student_t
except ImportError:
    student_t = None


Snapshot = dict[str, Any]


class EvaluationPolicy(Protocol):
    name: str

    @property
    def metadata(self) -> Mapping[str, Any]: ...

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int: ...


@dataclass
class ReferencePolicyAdapter:
    name: str
    policy_fn: PolicyFn
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int:
        del engine
        return ACTION_IDS[self.policy_fn(snapshot, rng)]


@dataclass
class RandomLegalPolicyAdapter:
    name: str = "random_legal"
    metadata: Mapping[str, Any] = field(
        default_factory=lambda: {"policy_type": "uniform legal random"}
    )

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int:
        del engine
        legal = [int(x) for x in np.flatnonzero(action_mask_from_snapshot(snapshot))]
        return int(rng.choice(legal))


@dataclass
class TabularPolicyAdapter:
    name: str
    result: TabularTrainingResult
    fallback_policy: PolicyFn = threshold_17_policy
    fallback_decisions: int = 0

    @property
    def metadata(self) -> Mapping[str, Any]:
        return self.result.metadata

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int:
        del engine
        observe_count = self.result.metadata.get("observation_mode") == "running_count"
        state = snapshot_to_state(snapshot, observe_count=observe_count)
        if state in self.result.policy:
            return int(self.result.policy[state])
        self.fallback_decisions += 1
        return ACTION_IDS[self.fallback_policy(snapshot, rng)]


@dataclass
class StaticTabularPolicyAdapter:
    """Deterministic snapshot of a tabular policy at a curve checkpoint."""

    name: str
    policy: Mapping[tuple[int, ...], int]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    fallback_policy: PolicyFn = threshold_17_policy
    fallback_decisions: int = 0
    observe_count: bool = False

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int:
        del engine
        state = snapshot_to_state(snapshot, observe_count=self.observe_count)
        if state in self.policy:
            return int(self.policy[state])
        self.fallback_decisions += 1
        return ACTION_IDS[self.fallback_policy(snapshot, rng)]


@dataclass
class LearnedPolicyAdapter:
    name: str
    agent: Any

    @property
    def metadata(self) -> Mapping[str, Any]:
        return getattr(self.agent, "metadata", {})

    def choose(
        self,
        engine: BlackjackEngine,
        snapshot: Snapshot,
        rng: Random,
    ) -> int:
        del engine, rng
        return int(self.agent.act(snapshot))


REFERENCE_POLICIES: dict[str, EvaluationPolicy] = {
    "random_legal": RandomLegalPolicyAdapter(),
    "threshold_17": ReferencePolicyAdapter(
        name="threshold_17",
        policy_fn=threshold_17_policy,
        metadata={"policy_type": "fixed threshold"},
    ),
    "basic_strategy_s17": ReferencePolicyAdapter(
        name="basic_strategy_s17",
        policy_fn=basic_strategy_6deck_s17_policy,
        metadata={
            "policy_type": "deck-matched legal fallback table",
            "reference_scope": "resolved by runner",
        },
    ),
}


def get_reference_policy(name: str, deck: str) -> EvaluationPolicy:
    if name != "basic_strategy_s17":
        return REFERENCE_POLICIES[name]
    if deck == "infinite":
        return ReferencePolicyAdapter(
            name="basic_strategy_s17",
            policy_fn=basic_strategy_infinite_s17_policy,
            metadata={
                "policy_type": "condition-matched legal fallback table",
                "reference_scope": "infinite-deck S17",
                "reference_policy_variant": "basic_strategy_infinite_s17",
            },
        )
    if deck == "finite_6deck":
        return ReferencePolicyAdapter(
            name="basic_strategy_s17",
            policy_fn=basic_strategy_6deck_s17_policy,
            metadata={
                "policy_type": "condition-matched legal fallback table",
                "reference_scope": "6-deck S17 DAS",
                "reference_policy_variant": "basic_strategy_6deck_s17",
            },
        )
    basic_strategy_policy_for_deck(deck)
    raise AssertionError("unreachable")


def _critical_value(df: int) -> float | None:
    if df <= 0:
        return None
    if student_t is None:
        return 1.959963984540054
    return float(student_t.ppf(0.975, df))


def _iid_uncertainty(
    values: np.ndarray,
) -> tuple[float | None, float | None, float | None]:
    if len(values) < 2:
        return None, None, None
    mean = float(values.mean())
    se = float(values.std(ddof=1) / sqrt(len(values)))
    critical = _critical_value(len(values) - 1)
    if critical is None:
        return None, None, None
    margin = critical * se
    return se, mean - margin, mean + margin


def _clustered_uncertainty(
    values: np.ndarray,
    cluster_ids: np.ndarray,
) -> tuple[float | None, float | None, float | None, int]:
    clusters = np.unique(cluster_ids)
    count = len(clusters)
    if count < 2:
        return None, None, None, count
    mean = float(values.mean())
    residual_sums = np.asarray(
        [float(np.sum(values[cluster_ids == cluster] - mean)) for cluster in clusters]
    )
    variance = (
        count / (count - 1) * float(np.sum(residual_sums**2)) / (len(values) ** 2)
    )
    se = sqrt(max(0.0, variance))
    critical = _critical_value(count - 1)
    if critical is None:
        return None, None, None, count
    margin = critical * se
    return se, mean - margin, mean + margin, count


def verify_evaluation_metrics(
    record: Mapping[str, Any],
    *,
    prefix: str = "",
    episodes_field: str = "eval_episodes",
    allowed_actions: Collection[str] = ACTIONS,
    count_buckets_expected: bool | None = None,
) -> None:
    """Check evaluation rates against counts before reusing artifacts.

    The same checks apply to final evaluations and the prefixed curve
    metrics. A zero decision count is valid when all evaluated rounds
    resolve on the initial deal. Rates conditional on zero legal
    opportunities must be null.
    """

    def counter(name: str) -> int:
        key = f"{prefix}{name}"
        value = record.get(key)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        return value

    def number(name: str) -> float:
        key = f"{prefix}{name}"
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
            raise ValueError(f"{key} must be a finite number")
        return float(value)

    def ratio(name: str, numerator: int, denominator: int, *, null_if_empty: bool = False) -> None:
        key = f"{prefix}{name}"
        if denominator == 0 and null_if_empty:
            if key not in record or record[key] is not None:
                raise ValueError(f"{key} must be null when its denominator is zero")
            return
        expected = numerator / denominator if denominator else 0.0
        if not isclose(number(name), expected, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{key} disagrees with its counts")

    episodes = counter(episodes_field)
    if episodes == 0:
        raise ValueError("evaluation must contain at least one round")
    decisions = counter("evaluation_transitions")
    if not isclose(number("total_net_return") / episodes, number("mean_return"), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("evaluation payoff total and mean return disagree")
    chosen_total = 0
    for action in ACTIONS:
        chosen = counter(f"{action}_count")
        legal = counter(f"{action}_legal_opportunity_count")
        if chosen > legal or legal > decisions:
            raise ValueError(f"{action}: require chosen <= legal opportunities <= decisions")
        if action not in allowed_actions and (chosen or legal):
            raise ValueError(f"{action} is disabled in this action setting")
        chosen_total += chosen
        ratio(f"{action}_rate", chosen, decisions)
        ratio(f"{action}_legal_opportunity_rate", legal, decisions)
        ratio(f"{action}_use_given_legal_rate", chosen, legal, null_if_empty=True)
    if chosen_total != decisions:
        raise ValueError("action counts do not sum to evaluation decisions")
    for name in ("illegal_action", "fallback_decision"):
        count = counter(f"{name}_count")
        if count > decisions:
            raise ValueError(f"{name} count exceeds evaluation decisions")
        ratio(f"{name}_rate", count, decisions)
    agreement_decisions = counter("agreement_decisions")
    if agreement_decisions > decisions:
        raise ValueError("agreement decisions exceed evaluation decisions")
    if agreement_decisions == 0:
        key = f"{prefix}basic_strategy_agreement_rate"
        if key not in record or record[key] is not None:
            raise ValueError("agreement rate must be null when no comparisons were made")
    elif not 0.0 <= number("basic_strategy_agreement_rate") <= 1.0:
        raise ValueError("agreement rate must lie between zero and one")
    outcome_rates = [number(f"{outcome}_rate") for outcome in ("win", "push", "loss")]
    if any(rate < 0.0 or rate > 1.0 for rate in outcome_rates) or not isclose(sum(outcome_rates), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("win, push, and loss rates must sum to one")
    if count_buckets_expected is not None:
        visits_total = 0
        for bucket in range(5):
            visits = counter(f"count_bucket_{bucket}_visits")
            if visits > decisions:
                raise ValueError("count-bucket visits exceed evaluation decisions")
            visits_total += visits
            ratio(f"count_bucket_{bucket}_rate", visits, decisions)
        if visits_total != (decisions if count_buckets_expected else 0):
            raise ValueError("count-bucket visits disagree with the dealing model")


def evaluate_policy(
    *,
    policy: EvaluationPolicy,
    engine_cls: type[BlackjackEngine],
    rules: Rules,
    seed: int,
    episodes: int,
    engine_kwargs: dict[str, object] | None = None,
    strict_legal: bool = True,
    agreement_policy: PolicyFn | None = None,
) -> dict[str, Any]:
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")

    engine = engine_cls(
        rules=rules,
        seed=seed,
        **dict(engine_kwargs or {}),
    )
    rng = Random(derive_seed(seed, "evaluation_policy"))
    reference_rng = Random(derive_seed(seed, "evaluation_reference"))
    returns: list[float] = []
    wagers: list[float] = []
    shoe_ids: list[int] = []
    action_counts: defaultdict[int, int] = defaultdict(int)
    legal_opportunity_counts: defaultdict[int, int] = defaultdict(int)
    count_bucket_visits: defaultdict[int, int] = defaultdict(int)
    illegal_attempts = 0
    decisions = 0
    agreement_count = 0
    agreement_n = 0
    if hasattr(policy, "fallback_decisions"):
        policy.fallback_decisions = 0

    for _ in range(episodes):
        snapshot: Snapshot = engine.new_round(1)  # type: ignore[assignment]
        shoe_ids.append(int(snapshot.get("shoe_id", 0)))
        while not bool(snapshot["round_over"]):
            if "count_bucket" in snapshot:
                count_bucket_visits[int(snapshot["count_bucket"])] += 1
            legal_mask = action_mask_from_snapshot(snapshot)
            for legal_action_id in np.flatnonzero(legal_mask):
                legal_opportunity_counts[int(legal_action_id)] += 1
            # $A_t$ selected under the fitted policy.
            action_id = int(policy.choose(engine, snapshot, rng))
            if action_id < 0 or action_id >= N_ACTIONS or not legal_mask[action_id]:
                illegal_attempts += 1
                if strict_legal:
                    legal = [
                        ID_TO_ACTION[index] for index in np.flatnonzero(legal_mask)
                    ]
                    raise ValueError(
                        f"{policy.name} selected illegal action {action_id}; "
                        f"legal={legal}"
                    )
                action_id = int(np.flatnonzero(legal_mask)[0])

            if agreement_policy is not None:
                reference_action = agreement_policy(snapshot, reference_rng)
                agreement_count += int(ACTION_IDS[reference_action] == action_id)
                agreement_n += 1
            action_counts[action_id] += 1
            decisions += 1
            snapshot = engine.step(ID_TO_ACTION[action_id])  # type: ignore[assignment]

        result = snapshot.get("result")
        if result is None:
            raise RuntimeError("round ended without a result")
        returns.append(float(result["total_payout"]))
        wagers.append(sum(float(hand["bet"]) for hand in result["player_hands"]))

    values = np.asarray(returns, dtype=float)
    wager_values = np.asarray(wagers, dtype=float)
    cluster_ids = np.asarray(shoe_ids, dtype=int)
    if hasattr(engine, "shoe_id"):
        se, low, high, cluster_count = _clustered_uncertainty(
            values,
            cluster_ids,
        )
        uncertainty_unit = "shoe"
    else:
        se, low, high = _iid_uncertainty(values)
        cluster_count = episodes
        uncertainty_unit = "round"

    # $\widehat{J}_{f,d,c,s}$: total net payoff divided by dealt rounds.
    mean_return = float(values.mean())
    metadata = policy.metadata
    row: dict[str, Any] = {
        "agent": policy.name,
        "evaluation_seed": seed,
        "eval_episodes": episodes,
        "evaluation_transitions": decisions,
        "mean_return": mean_return,
        "total_net_return": float(values.sum()),
        "std_return": float(values.std(ddof=1)) if len(values) > 1 else None,
        "return_se": se,
        "return_ci95_low": low,
        "return_ci95_high": high,
        "uncertainty_unit": uncertainty_unit,
        "cluster_count": cluster_count,
        "return_per_total_wager": float(values.sum() / wager_values.sum()),
        "mean_total_wager": float(wager_values.mean()),
        "win_rate": float(np.mean(values > 0)),
        "push_rate": float(np.mean(values == 0)),
        "loss_rate": float(np.mean(values < 0)),
        "illegal_action_count": illegal_attempts,
        "illegal_action_rate": illegal_attempts / decisions if decisions else 0.0,
        "fallback_decision_count": int(getattr(policy, "fallback_decisions", 0)),
        "fallback_decision_rate": (
            int(getattr(policy, "fallback_decisions", 0)) / decisions
            if decisions
            else 0.0
        ),
        "basic_strategy_agreement_rate": (
            agreement_count / agreement_n if agreement_n else None
        ),
        "agreement_decisions": agreement_n,
    }
    for action_id, action_name in ID_TO_ACTION.items():
        count = int(action_counts[action_id])
        legal_count = int(legal_opportunity_counts[action_id])
        row[f"{action_name}_count"] = count
        row[f"{action_name}_rate"] = count / decisions if decisions else 0.0
        row[f"{action_name}_legal_opportunity_count"] = legal_count
        row[f"{action_name}_legal_opportunity_rate"] = (
            legal_count / decisions if decisions else 0.0
        )
        row[f"{action_name}_use_given_legal_rate"] = (
            count / legal_count if legal_count else None
        )
    for bucket in range(5):
        row[f"count_bucket_{bucket}_visits"] = int(count_bucket_visits[bucket])
        row[f"count_bucket_{bucket}_rate"] = (
            count_bucket_visits[bucket] / decisions if decisions else 0.0
        )

    for key in (
        "protocol_id",
        "algorithm",
        "implementation",
        "reward_definition",
        "credit_assignment",
        "gamma",
        "budget_unit",
        "requested_budget",
        "transitions",
        "episodes",
        "decision_training_episodes",
        "auto_resolved_training_rounds",
        "budget_overshoot",
        "training_illegal_action_count",
        "observation_mode",
        "engine_seed",
        "exploration_seed",
        "algorithm_seed",
        "training_device",
        "torch_num_threads",
        "torch_deterministic_algorithms",
        "torch_deterministic_warn_only",
        "n_steps",
        "exploration_anneal_decisions",
        "exploration_fraction",
        "exploration_initial_eps",
        "exploration_final_eps",
        "reference_scope",
        "reference_policy_variant",
    ):
        if key in metadata:
            output_key = {
                "transitions": "actual_transitions",
                "episodes": "actual_training_episodes",
            }.get(key, key)
            row[output_key] = metadata[key]
    row.setdefault("budget_unit", "none")
    row.setdefault("requested_budget", 0)
    row.setdefault("actual_transitions", 0)
    row.setdefault("actual_training_episodes", 0)
    row.setdefault("budget_overshoot", 0)
    row.setdefault("training_illegal_action_count", 0)
    verify_evaluation_metrics(row, count_buckets_expected=hasattr(engine, "shoe_id"))
    return row
