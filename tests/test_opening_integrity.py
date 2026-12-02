"""Recalculate fitted opening gaps rather than trusting the number of rows."""
from __future__ import annotations

from copy import deepcopy

import pytest

from blackjack_rl.diagnostics.opening import (
    evaluate_opening_actions,
    verify_opening_benchmark,
)
from blackjack_rl.experiments.evaluation import ReferencePolicyAdapter
from blackjack_rl.experiments.reference import threshold_17_policy
from blackjack_rl.validation.opening_oracle import generate_opening_oracle_tables


@pytest.fixture(scope="module")
def opening_fixture():
    oracle = generate_opening_oracle_tables()["C1"]
    fitted = evaluate_opening_actions(policy=ReferencePolicyAdapter("threshold_17", threshold_17_policy),
                                     condition_name="hit_stand", public_seed=1001, oracle_rows=oracle)
    return oracle, fitted


@pytest.mark.parametrize("tamper", ["duplicate", "gap", "weight", "summary", "illegal", "decimal", "optimal"])
def test_exact_opening_verification_detects_invalid_values(opening_fixture, tamper: str) -> None:
    oracle, fitted = opening_fixture
    verify_opening_benchmark(fitted.summary, fitted.state_rows, oracle)
    summary = deepcopy(fitted.summary)
    rows = deepcopy(fitted.state_rows)
    if tamper == "duplicate":
        rows[1] = rows[0].copy()
    elif tamper == "gap":
        rows[0]["first_action_gap_fraction"] = "1"
    elif tamper == "weight":
        rows[0]["initial_deal_probability_fraction"] = "1"
    elif tamper == "summary":
        summary["opening_first_action_gap_per_round"] += 1
    elif tamper == "illegal":
        rows[0]["chosen_action"] = "split"
    elif tamper == "decimal":
        rows[0]["weighted_first_action_gap"] += 1
    else:
        rows[0]["chosen_action_is_optimal"] = 1 - rows[0]["chosen_action_is_optimal"]
    with pytest.raises(ValueError):
        verify_opening_benchmark(summary, rows, oracle)
