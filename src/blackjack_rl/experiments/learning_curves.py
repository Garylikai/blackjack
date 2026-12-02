"""Prespecified, algorithm-independent learning-curve evaluation."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.experiments.evaluation import EvaluationPolicy, evaluate_policy
from blackjack_rl.experiments.reference import basic_strategy_policy_for_engine
from blackjack_rl.experiments.seeding import derive_seed

FROZEN_CURVE_INTERVAL = 10_000
FROZEN_CURVE_EVAL_EPISODES = 2_000

_CURVE_METRICS = (
    "evaluation_transitions",
    "mean_return",
    "total_net_return",
    "std_return",
    "return_se",
    "return_ci95_low",
    "return_ci95_high",
    "uncertainty_unit",
    "cluster_count",
    "return_per_total_wager",
    "mean_total_wager",
    "win_rate",
    "push_rate",
    "loss_rate",
    "illegal_action_count",
    "illegal_action_rate",
    "fallback_decision_count",
    "fallback_decision_rate",
    "basic_strategy_agreement_rate",
    "agreement_decisions",
    "stand_count",
    "stand_rate",
    "stand_legal_opportunity_count",
    "stand_legal_opportunity_rate",
    "stand_use_given_legal_rate",
    "hit_count",
    "hit_rate",
    "hit_legal_opportunity_count",
    "hit_legal_opportunity_rate",
    "hit_use_given_legal_rate",
    "double_count",
    "double_rate",
    "double_legal_opportunity_count",
    "double_legal_opportunity_rate",
    "double_use_given_legal_rate",
    "split_count",
    "split_rate",
    "split_legal_opportunity_count",
    "split_legal_opportunity_rate",
    "split_use_given_legal_rate",
)


def curve_evaluation_seed(
    *,
    training_seed: int,
    checkpoint_decisions: int,
) -> int:
    """Pair evaluation streams across algorithms, conditions, and deck models."""
    return derive_seed(
        training_seed,
        "learning_curve_evaluation",
        index=int(checkpoint_decisions),
    )


def evaluate_curve_checkpoint(
    *,
    policy: EvaluationPolicy,
    engine_cls: type[BlackjackEngine],
    rules: Rules,
    engine_kwargs: dict[str, object] | None,
    training_seed: int,
    checkpoint_decisions: int,
    actual_training_decisions: int,
    episodes: int,
) -> dict[str, Any]:
    """Evaluate one deterministic checkpoint using the frozen common protocol."""
    if checkpoint_decisions <= 0:
        raise ValueError("checkpoint_decisions must be positive")
    if actual_training_decisions < checkpoint_decisions:
        raise ValueError("actual_training_decisions must reach checkpoint_decisions")
    if episodes <= 0:
        raise ValueError("curve evaluation episodes must be positive")

    evaluation_seed = curve_evaluation_seed(
        training_seed=training_seed,
        checkpoint_decisions=checkpoint_decisions,
    )
    start = perf_counter()
    metrics = evaluate_policy(
        policy=policy,
        engine_cls=engine_cls,
        rules=rules,
        seed=evaluation_seed,
        episodes=episodes,
        engine_kwargs=engine_kwargs,
        strict_legal=True,
        agreement_policy=basic_strategy_policy_for_engine(engine_cls),
    )
    elapsed = perf_counter() - start

    row: dict[str, Any] = {
        "checkpoint_decisions": int(checkpoint_decisions),
        "actual_training_decisions": int(actual_training_decisions),
        "checkpoint_overshoot": (
            int(actual_training_decisions) - int(checkpoint_decisions)
        ),
        "independent_eval_seed": evaluation_seed,
        "independent_eval_episodes": int(episodes),
        "curve_eval_wall_seconds": elapsed,
    }
    for key in _CURVE_METRICS:
        if key in metrics:
            row[f"independent_eval_{key}"] = metrics[key]
    return row
