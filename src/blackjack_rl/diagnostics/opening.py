"""Exact first-action benchmark for fitted infinite-deck policies."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from random import Random
from typing import Any

import numpy as np

from blackjack_rl.engine.base import BlackjackEngine
from blackjack_rl.env import ID_TO_ACTION, action_mask_from_snapshot
from blackjack_rl.experiments.conditions import get_condition
from blackjack_rl.experiments.evaluation import EvaluationPolicy
from blackjack_rl.experiments.seeding import derive_seed
from blackjack_rl.validation.opening_oracle import ACTIONS, opening_snapshot

OPENING_BENCHMARK_ID = "learned_first_action"


@dataclass(frozen=True)
class OpeningBenchmark:
    summary: dict[str, Any]
    state_rows: list[dict[str, Any]]


def evaluate_opening_actions(
    *,
    policy: EvaluationPolicy,
    condition_name: str,
    public_seed: int,
    oracle_rows: list[dict[str, Any]],
) -> OpeningBenchmark:
    """Evaluate a fitted policy at every canonical non-natural opening state."""

    rules = get_condition(condition_name).rules
    engine = BlackjackEngine(
        rules=rules, seed=derive_seed(public_seed, "opening_engine")
    )
    policy_rng = Random(derive_seed(public_seed, "opening_benchmark_policy"))
    mutable_policy: Any = policy
    prior_fallback = getattr(mutable_policy, "fallback_decisions", None)
    if prior_fallback is not None:
        mutable_policy.fallback_decisions = 0

    state_rows: list[dict[str, Any]] = []
    # $\overline{g}_c=\sum_o p_c(o)g_c(o)$.
    opening_first_action_gap_per_round = Fraction(0)
    decision_mass = Fraction(0)  # $\sum_o p_c(o)$.
    optimal_count = 0
    try:
        for row in oracle_rows:
            snapshot = opening_snapshot(
                int(row["representative_player_card_1"]),
                int(row["representative_player_card_2"]),
                int(row["dealer_upcard"]),
                condition_name,
            )
            action_id = int(policy.choose(engine, snapshot, policy_rng))
            legal_mask = action_mask_from_snapshot(snapshot)
            if action_id not in ID_TO_ACTION or not bool(legal_mask[action_id]):
                legal = [ID_TO_ACTION[index] for index in np.flatnonzero(legal_mask)]
                raise RuntimeError(
                    f"learned policy chose illegal opening action {action_id}; "
                    f"legal={legal}"
                )
            action = ID_TO_ACTION[action_id]
            # $q_c^*(o,a)$: exact action values under optimal continuation.
            value_map = {
                name: (
                    Fraction(row[f"value_{name}_fraction"])
                    if row[f"value_{name}_fraction"] is not None
                    else None
                )
                for name in ACTIONS
            }
            available_values = {
                name: value for name, value in value_map.items() if value is not None
            }
            if action not in available_values:
                raise RuntimeError(
                    "oracle table does not contain the chosen legal action"
                )
            best = max(available_values.values())
            # $g_c(o)$: exact best value minus the learned first-action value.
            gap = best - available_values[action]
            if gap < 0:
                raise ArithmeticError("exact first-action gap cannot be negative")
            # $p_c(o)$.
            weight = Fraction(row["initial_deal_probability_fraction"])
            # $\overline{g}_c$: probability-weighted gap per dealt round.
            opening_first_action_gap_per_round += weight * gap
            decision_mass += weight
            is_optimal = action in set(row["optimal_actions"])
            optimal_count += int(is_optimal)
            state_rows.append(
                {
                    "benchmark_id": OPENING_BENCHMARK_ID,
                    "oracle_condition": row["condition"],
                    "encoded_state": row["encoded_state"],
                    "representative_player_card_1": row["representative_player_card_1"],
                    "representative_player_card_2": row["representative_player_card_2"],
                    "dealer_upcard": row["dealer_upcard"],
                    "pair_origin": row["pair_origin"],
                    "legal_actions": row["legal_actions"],
                    "optimal_actions": row["optimal_actions"],
                    "chosen_action": action,
                    "chosen_action_is_optimal": int(is_optimal),
                    "initial_deal_probability_fraction": str(weight),
                    "first_action_gap_fraction": str(gap),
                    "weighted_first_action_gap_fraction": str(weight * gap),
                    "first_action_gap": float(gap),
                    "weighted_first_action_gap": float(weight * gap),
                }
            )
        fallback_count = int(getattr(mutable_policy, "fallback_decisions", 0))
    finally:
        if prior_fallback is not None:
            mutable_policy.fallback_decisions = prior_fallback

    if not state_rows or decision_mass <= 0:
        raise RuntimeError("opening benchmark contains no decision states")
    summary = {
        "benchmark_id": OPENING_BENCHMARK_ID,
        "benchmark_scope": "infinite-deck first action with exact optimal continuation",
        "oracle_condition": state_rows[0]["oracle_condition"],
        "exact_opening_state_count": len(state_rows),
        "optimal_first_action_count": optimal_count,
        "optimal_first_action_rate": optimal_count / len(state_rows),
        "decision_state_deal_mass_fraction": str(decision_mass),
        "opening_first_action_gap_per_round_fraction": str(
            opening_first_action_gap_per_round
        ),
        "opening_first_action_gap_per_round": float(opening_first_action_gap_per_round),
        "opening_first_action_gap_given_decision": float(
            opening_first_action_gap_per_round / decision_mass
        ),
        "opening_benchmark_fallback_count": fallback_count,
        "policy_query_seed": derive_seed(public_seed, "opening_benchmark_policy"),
    }
    return OpeningBenchmark(summary=summary, state_rows=state_rows)


def verify_opening_benchmark(
    summary: dict[str, Any],
    state_rows: list[dict[str, Any]],
    oracle_rows: list[dict[str, Any]],
) -> None:
    """Recalculate stored gaps from the frozen exact action-value table.

    A correct row count alone cannot detect duplicated states or an
    incorrect payoff sign. All state probabilities and gaps are
    checked as fractions.
    """
    import math

    oracle_index = {tuple(row["encoded_state"]): row for row in oracle_rows}
    state_index = {tuple(row["encoded_state"]): row for row in state_rows}
    if len(state_index) != len(state_rows) or set(state_index) != set(oracle_index):
        raise ValueError("opening benchmark states are duplicated, missing, or unexpected")
    gap_per_round = Fraction(0)  # $\overline{g}_c=\sum_o p_c(o)g_c(o)$.
    decision_mass = Fraction(0)  # $\sum_o p_c(o)$.
    optimal_count = 0
    for key, row in state_index.items():
        oracle = oracle_index[key]
        if row["oracle_condition"] != oracle["condition"]:
            raise ValueError("opening state condition differs from its oracle")
        action = row["chosen_action"]
        values = {
            name: Fraction(oracle[f"value_{name}_fraction"])
            for name in ACTIONS if oracle[f"value_{name}_fraction"] is not None
        # $q_c^*(o,a)$, with optimal continuation after the first action.
        }
        if action not in values:
            raise ValueError("opening benchmark contains an illegal chosen action")
        # $p_c(o)$.
        weight = Fraction(oracle["initial_deal_probability_fraction"])
        gap = max(values.values()) - values[action]  # $g_c(o)$.
        if (
            Fraction(row["initial_deal_probability_fraction"]) != weight
            or Fraction(row["first_action_gap_fraction"]) != gap
            or Fraction(row["weighted_first_action_gap_fraction"]) != weight * gap
        ):
            raise ValueError("opening state probability or exact gap differs from its oracle")
        for name, expected in (("first_action_gap", gap), ("weighted_first_action_gap", weight * gap)):
            if not math.isclose(float(row[name]), float(expected), rel_tol=0, abs_tol=1e-12):
                raise ValueError("opening state decimal gap differs from its exact fraction")
        optimal = int(gap == 0)
        if row["chosen_action_is_optimal"] != optimal:
            raise ValueError("opening optimal-action indicator is incorrect")
        gap_per_round += weight * gap
        decision_mass += weight
        optimal_count += optimal
    if (
        summary["benchmark_id"] != OPENING_BENCHMARK_ID
        or summary["exact_opening_state_count"] != len(oracle_rows)
        or summary["optimal_first_action_count"] != optimal_count
        or summary["oracle_condition"] != oracle_rows[0]["condition"]
        or Fraction(summary["decision_state_deal_mass_fraction"]) != decision_mass
        or Fraction(summary["opening_first_action_gap_per_round_fraction"]) != gap_per_round
    ):
        raise ValueError("opening summary differs from its exact state rows")
    for name, expected_decimal in (
        ("opening_first_action_gap_per_round", float(gap_per_round)),
        ("opening_first_action_gap_given_decision", float(gap_per_round / decision_mass)),
        ("optimal_first_action_rate", optimal_count / len(oracle_rows)),
    ):
        if not math.isclose(float(summary[name]), expected_decimal, rel_tol=0, abs_tol=1e-12):
            raise ValueError("opening summary decimal value is inconsistent")
