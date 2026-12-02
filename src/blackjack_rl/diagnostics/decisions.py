r"""Paired decision-payoff diagnostics relative to basic strategy.

This module deliberately distinguishes policy disagreement from regret.
Basic strategy is a strong reference policy, but it is not treated as an
exact oracle. For every state visited by a learned policy,
the diagnostic estimates

    $\mathbb{E}[D_{c,k}|X_k]$,

the reference action value minus the learned-action value, using the
same continuation policy. Both branches take one prescribed action and
then follow basic strategy until the current round ends. The two
counterfactual branches start from deep copies of the same engine state
and therefore use common random numbers.

For independent card draws, summing the decision-level terms gives an
episodic performance-difference decomposition in expectation. For the
finite shoe, the calculation conditions on the current hidden shoe and
covers only the current round. It does not assign effects caused by
different card depletion in later rounds.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from random import Random
from typing import Any

import numpy as np

from blackjack_rl.engine.base import BlackjackEngine, Rules
from blackjack_rl.env import (
    ACTION_IDS,
    ID_TO_ACTION,
    N_ACTIONS,
    action_mask_from_snapshot,
)
from blackjack_rl.experiments.evaluation import EvaluationPolicy
from blackjack_rl.experiments.reference import PolicyFn, card_label_value
from blackjack_rl.experiments.seeding import derive_seed

Snapshot = dict[str, Any]
DIAGNOSTIC_PROTOCOL_ID = "paired_decision_payoffs"


@dataclass(frozen=True)
class DiagnosticEvaluation:
    summary: dict[str, Any]
    state_cells: list[dict[str, Any]]


def _diagnostic_count(row: Mapping[str, Any], key: str) -> int:
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{key} must be a nonnegative integer")
    return value


def _diagnostic_value(row: Mapping[str, Any], key: str) -> float:
    value = row[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{key} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{key} must be a finite number")
    return result


def _check_diagnostic_value(
    row: Mapping[str, Any], key: str, expected: float | None,
) -> None:
    if expected is None:
        if row[key] is not None:
            raise ValueError(f"{key} must be null when its denominator is zero")
    elif not math.isclose(
        _diagnostic_value(row, key), expected, rel_tol=1e-12, abs_tol=1e-12,
    ):
        raise ValueError(f"{key} disagrees with its underlying counts or sums")


def verify_decision_diagnostics(
    summary: Mapping[str, Any], state_cells: list[dict[str, Any]],
) -> None:
    """Recalculate diagnostic statistics from their counts and sums.

    This is an artifact-integrity check, not an additional statistical
    test. Inference still uses independent training seeds rather than
    state visits. Task metadata and the prescribed episode count are
    checked by the runner.
    """

    if summary["diagnostic_protocol_id"] != DIAGNOSTIC_PROTOCOL_ID:
        raise ValueError("diagnostic protocol identifier mismatch")
    episodes = _diagnostic_count(summary, "diagnostic_episodes")
    decisions = _diagnostic_count(summary, "diagnostic_decisions")
    agreements = _diagnostic_count(summary, "agreement_count")
    disagreements = _diagnostic_count(summary, "disagreement_count")
    if episodes <= 0 or agreements + disagreements != decisions:
        raise ValueError("invalid diagnostic episode or agreement counts")
    if _diagnostic_count(summary, "state_cell_count") != len(state_cells):
        raise ValueError("diagnostic state-cell count mismatch")

    total_visits = total_pairs = total_positive = total_negative = 0
    differences: list[float] = []
    squares: list[float] = []
    seen: set[tuple[Any, ...]] = set()
    cell_key_fields = (
        "hand_class", "player_total", "dealer_upcard_value", "soft",
        "can_double", "can_split", "two_card_hand", "raised_bet",
        "count_bucket", "learned_action", "reference_action", "error_type",
    )
    for cell in state_cells:
        key = tuple(cell[field] for field in cell_key_fields)
        if key in seen:
            raise ValueError("duplicate diagnostic state cell")
        seen.add(key)
        if (
            cell["diagnostic_protocol_id"] != DIAGNOSTIC_PROTOCOL_ID
            or cell["diagnostic_scope"] != summary["diagnostic_scope"]
            or _diagnostic_count(cell, "diagnostic_episodes") != episodes
            or _diagnostic_count(cell, "diagnostic_decisions") != decisions
        ):
            raise ValueError("diagnostic state-cell totals or protocol mismatch")
        visits = _diagnostic_count(cell, "visits")
        pairs = _diagnostic_count(cell, "counterfactual_pairs")
        positive = _diagnostic_count(cell, "positive_difference_count")
        negative = _diagnostic_count(cell, "negative_difference_count")
        chosen, reference = cell["learned_action"], cell["reference_action"]
        if chosen not in ACTION_IDS or reference not in ACTION_IDS:
            raise ValueError("unsupported diagnostic action")
        expected_pairs = visits if chosen != reference else 0
        if (
            visits <= 0 or visits > decisions
            or pairs != expected_pairs
            or _diagnostic_count(cell, "disagreements") != pairs
            or positive + negative > pairs
            or cell["error_type"] != _error_type(chosen, reference)
        ):
            raise ValueError("invalid diagnostic state-cell counts or action labels")

        difference = _diagnostic_value(cell, "paired_payoff_difference_sum")
        square = _diagnostic_value(cell, "paired_payoff_difference_square_sum")
        reference_payoff = _diagnostic_value(cell, "counterfactual_reference_payout_sum")
        learned_payoff = _diagnostic_value(cell, "counterfactual_learned_deviation_payout_sum")
        if (
            square < 0 or difference * difference > pairs * square + 1e-12
            or (square == 0) != (positive + negative == 0)
        ):
            raise ValueError("invalid diagnostic squared sum")
        if pairs == 0 and (difference or square or reference_payoff or learned_payoff):
            raise ValueError("agreement cell contains counterfactual payoffs")
        _check_diagnostic_value(
            cell, "paired_payoff_difference_sum", reference_payoff - learned_payoff,
        )
        for field, expected in (
            ("visit_rate_per_decision", visits / decisions),
            ("visits_per_round", visits / episodes),
            ("paired_payoff_difference_mean_per_visit", difference / visits),
            ("paired_payoff_difference_mean_per_disagreement", difference / pairs if pairs else 0.0),
            ("paired_payoff_difference_contribution_per_round", difference / episodes),
        ):
            _check_diagnostic_value(cell, field, expected)
        total_visits += visits
        total_pairs += pairs
        total_positive += positive
        total_negative += negative
        differences.append(difference)
        squares.append(square)

    if (
        total_visits != decisions or total_pairs != disagreements
        or total_positive != _diagnostic_count(summary, "positive_difference_count")
        or total_negative != _diagnostic_count(summary, "negative_difference_count")
        or _diagnostic_count(summary, "zero_or_agreement_count")
        != decisions - total_positive - total_negative
    ):
        raise ValueError("diagnostic state cells do not reproduce summary counts")
    difference_sum = math.fsum(differences)  # $\sum_k D_{c,k}$.
    for field, summary_expected in (
        ("paired_payoff_difference_sum", difference_sum),
        ("paired_payoff_difference_square_sum", math.fsum(squares)),
        ("agreement_rate", agreements / decisions if decisions else None),
        ("paired_payoff_difference_per_decision", difference_sum / decisions if decisions else None),
        ("paired_payoff_difference_per_round", difference_sum / episodes),
        ("paired_payoff_difference_per_disagreement", difference_sum / disagreements if disagreements else 0.0),
        ("positive_difference_rate", total_positive / decisions if decisions else None),
        ("negative_difference_rate", total_negative / decisions if decisions else None),
    ):
        _check_diagnostic_value(summary, field, summary_expected)


def _active_hand(snapshot: Snapshot) -> Mapping[str, Any]:
    if bool(snapshot["round_over"]):
        raise ValueError("terminal snapshot has no active hand")
    return snapshot["hands"][int(snapshot["active_index"])]


def _hand_class(snapshot: Snapshot) -> str:
    hand = _active_hand(snapshot)
    cards = list(hand["cards"])
    values = [card_label_value(card) for card in cards]
    if len(values) == 2 and values[0] == values[1]:
        return "pair"
    if bool(hand["soft"]):
        return "soft"
    return "hard"


def _error_type(chosen_action: str, reference_action: str) -> str:
    if chosen_action == reference_action:
        return "agreement"
    if reference_action == "double":
        return "missed_double"
    if chosen_action == "double":
        return "nonreference_double"
    if reference_action == "split":
        return "missed_split"
    if chosen_action == "split":
        return "nonreference_split"
    return f"{chosen_action}_instead_of_{reference_action}"


def _terminal_return(snapshot: Snapshot) -> float:
    result = snapshot.get("result")
    if result is None:
        raise RuntimeError("counterfactual round ended without a result")
    return float(result["total_payout"])


def _reference_action_id(
    reference_policy: PolicyFn,
    snapshot: Snapshot,
    rng: Random,
) -> int:
    name = reference_policy(snapshot, rng)
    try:
        action_id = ACTION_IDS[name]
    except KeyError as exc:
        raise ValueError(
            f"reference policy selected unsupported primary action {name!r}"
        ) from exc
    mask = action_mask_from_snapshot(snapshot)
    if not bool(mask[action_id]):
        legal = [ID_TO_ACTION[index] for index in np.flatnonzero(mask)]
        raise ValueError(
            f"reference policy selected illegal action {name!r}; legal={legal}"
        )
    return int(action_id)


def _rollout_first_action_then_reference(
    *,
    engine: BlackjackEngine,
    first_action_id: int,
    reference_policy: PolicyFn,
    reference_rng: Random,
) -> float:
    """Clone one live engine, take one action, then follow the reference."""

    branch = copy.deepcopy(engine)
    snapshot: Snapshot = branch.snapshot()  # type: ignore[assignment]
    mask = action_mask_from_snapshot(snapshot)
    if (
        first_action_id < 0
        or first_action_id >= N_ACTIONS
        or not bool(mask[first_action_id])
    ):
        raise ValueError("counterfactual first action must be legal")
    snapshot = branch.step(ID_TO_ACTION[first_action_id])  # type: ignore[assignment]
    while not bool(snapshot["round_over"]):
        action_id = _reference_action_id(
            reference_policy,
            snapshot,
            reference_rng,
        )
        snapshot = branch.step(ID_TO_ACTION[action_id])  # type: ignore[assignment]
    return _terminal_return(snapshot)


def paired_payoff_difference(
    *,
    engine: BlackjackEngine,
    learned_action_id: int,
    reference_action_id: int,
    reference_policy: PolicyFn,
    diagnostic_seed: int,
) -> tuple[float | None, float | None, float]:
    """Return two branch payoffs and $D_{c,k}$, reference minus learned.

    Both branches follow basic strategy after the first action. A signed
    realization can be negative even when the reference choice is best
    in expectation. Matching card draws changes variance,
    not the definition.
    """

    if learned_action_id == reference_action_id:
        # The two branches are identical.
        # Returning exact zero avoids unnecessary simulation noise and reduces diagnostic cost.
        return None, None, 0.0
    learned_rng = Random(diagnostic_seed)
    reference_rng = Random(diagnostic_seed)
    # $G^B_{c,k}(a_{L,c,k})$.
    learned_value = _rollout_first_action_then_reference(
        engine=engine,
        first_action_id=learned_action_id,
        reference_policy=reference_policy,
        reference_rng=learned_rng,
    )
    # $G^B_{c,k}(a_{B,c,k})$.
    reference_value = _rollout_first_action_then_reference(
        engine=engine,
        first_action_id=reference_action_id,
        reference_policy=reference_policy,
        reference_rng=reference_rng,
    )
    paired_difference = reference_value - learned_value  # $D_{c,k}$.
    return reference_value, learned_value, paired_difference


def evaluate_policy_with_decision_diagnostics(
    *,
    policy: EvaluationPolicy,
    engine_cls: type[BlackjackEngine],
    rules: Rules,
    seed: int,
    episodes: int,
    reference_policy: PolicyFn,
    engine_kwargs: dict[str, object] | None = None,
) -> DiagnosticEvaluation:
    """Evaluate a learned policy and aggregate paired decision-payoff differences."""

    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes <= 0:
        raise ValueError("episodes must be a positive integer")

    engine = engine_cls(rules=rules, seed=seed, **dict(engine_kwargs or {}))
    policy_rng = Random(derive_seed(seed, "diagnostic_policy"))
    reference_rng = Random(derive_seed(seed, "diagnostic_reference"))
    diagnostic_seed_rng = Random(derive_seed(seed, "diagnostic_branches"))

    cells: dict[tuple[object, ...], dict[str, Any]] = {}
    returns: list[float] = []
    decisions = 0
    disagreements = 0
    # $D_{c,k}$: basic-action payoff minus learned-action payoff.
    difference_sum = 0.0  # $\sum_k D_{c,k}$.
    # $\sum_k D_{c,k}^2$, a descriptive second moment.
    difference_square_sum = 0.0
    positive_difference_count = 0
    negative_difference_count = 0

    for _episode_index in range(episodes):
        snapshot: Snapshot = engine.new_round(1)  # type: ignore[assignment]
        while not bool(snapshot["round_over"]):
            mask = action_mask_from_snapshot(snapshot)
            learned_action_id = int(policy.choose(engine, snapshot, policy_rng))
            if (
                learned_action_id < 0
                or learned_action_id >= N_ACTIONS
                or not bool(mask[learned_action_id])
            ):
                legal = [ID_TO_ACTION[index] for index in np.flatnonzero(mask)]
                raise ValueError(
                    f"{policy.name} selected illegal action "
                    f"{learned_action_id}; legal={legal}"
                )
            reference_action_id = _reference_action_id(
                reference_policy,
                snapshot,
                reference_rng,
            )
            learned_action = ID_TO_ACTION[learned_action_id]
            reference_action = ID_TO_ACTION[reference_action_id]
            hand = _active_hand(snapshot)
            legal_actions = tuple(ID_TO_ACTION[index] for index in np.flatnonzero(mask))
            error_type = _error_type(learned_action, reference_action)
            diagnostic_seed = diagnostic_seed_rng.randrange(0, 2**63)
            reference_value, learned_deviation_value, difference = (
                paired_payoff_difference(
                    engine=engine,
                    learned_action_id=learned_action_id,
                    reference_action_id=reference_action_id,
                    reference_policy=reference_policy,
                    diagnostic_seed=diagnostic_seed,
                )
            )

            key = (
                _hand_class(snapshot),
                int(hand["total"]),
                int(snapshot["dealer_upcard_value"]),
                bool(hand["soft"]),
                bool("double" in legal_actions),
                bool("split" in legal_actions),
                bool(len(hand["cards"]) == 2),
                bool(float(hand["bet"]) > 1.0),
                int(snapshot.get("count_bucket", -1)),
                learned_action,
                reference_action,
                error_type,
            )
            if key not in cells:
                cells[key] = {
                    "diagnostic_protocol_id": DIAGNOSTIC_PROTOCOL_ID,
                    "hand_class": key[0],
                    "player_total": key[1],
                    "dealer_upcard_value": key[2],
                    "soft": int(key[3]),
                    "can_double": int(key[4]),
                    "can_split": int(key[5]),
                    "two_card_hand": int(key[6]),
                    "raised_bet": int(key[7]),
                    "count_bucket": key[8],
                    "learned_action": key[9],
                    "reference_action": key[10],
                    "error_type": key[11],
                    "visits": 0,
                    "disagreements": 0,
                    "paired_payoff_difference_sum": 0.0,
                    "paired_payoff_difference_square_sum": 0.0,
                    "positive_difference_count": 0,
                    "negative_difference_count": 0,
                    "counterfactual_reference_payout_sum": 0.0,
                    "counterfactual_learned_deviation_payout_sum": 0.0,
                    "counterfactual_pairs": 0,
                }
            cell = cells[key]
            cell["visits"] = int(cell["visits"]) + 1
            cell["paired_payoff_difference_sum"] = (
                float(cell["paired_payoff_difference_sum"]) + difference
            )
            cell["paired_payoff_difference_square_sum"] = (
                float(cell["paired_payoff_difference_square_sum"])
                + difference * difference
            )

            decisions += 1
            difference_sum += difference
            difference_square_sum += difference * difference
            if learned_action_id != reference_action_id:
                if reference_value is None or learned_deviation_value is None:
                    raise AssertionError("disagreement must produce two branch values")
                disagreements += 1
                cell["disagreements"] = int(cell["disagreements"]) + 1
                cell["counterfactual_pairs"] = int(cell["counterfactual_pairs"]) + 1
                cell["counterfactual_reference_payout_sum"] = float(
                    cell["counterfactual_reference_payout_sum"]
                ) + float(reference_value)
                cell["counterfactual_learned_deviation_payout_sum"] = float(
                    cell["counterfactual_learned_deviation_payout_sum"]
                ) + float(learned_deviation_value)
                if difference > 0:
                    positive_difference_count += 1
                    cell["positive_difference_count"] = (
                        int(cell["positive_difference_count"]) + 1
                    )
                elif difference < 0:
                    negative_difference_count += 1
                    cell["negative_difference_count"] = (
                        int(cell["negative_difference_count"]) + 1
                    )

            snapshot = engine.step(learned_action)  # type: ignore[assignment]

        returns.append(_terminal_return(snapshot))

    scope = (
        "episodic_performance_difference_in_expectation"
        if not hasattr(engine, "shoe_id")
        else "within_round_conditional_shoe_diagnostic"
    )
    state_rows: list[dict[str, Any]] = []
    for cell in cells.values():
        visits = int(cell["visits"])
        pairs = int(cell["counterfactual_pairs"])
        cell["diagnostic_episodes"] = episodes
        cell["diagnostic_decisions"] = decisions
        cell["visit_rate_per_decision"] = visits / decisions if decisions else 0.0
        cell["visits_per_round"] = visits / episodes
        cell["paired_payoff_difference_mean_per_visit"] = (
            float(cell["paired_payoff_difference_sum"]) / visits if visits else None
        )
        cell["paired_payoff_difference_mean_per_disagreement"] = (
            float(cell["paired_payoff_difference_sum"]) / pairs if pairs else 0.0
        )
        cell["paired_payoff_difference_contribution_per_round"] = (
            float(cell["paired_payoff_difference_sum"]) / episodes
        )
        cell["diagnostic_scope"] = scope
        state_rows.append(cell)

    state_rows.sort(
        key=lambda row: (
            str(row["hand_class"]),
            int(row["player_total"]),
            int(row["dealer_upcard_value"]),
            str(row["reference_action"]),
            str(row["learned_action"]),
        )
    )
    values = np.asarray(returns, dtype=float)
    summary: dict[str, Any] = {
        "diagnostic_protocol_id": DIAGNOSTIC_PROTOCOL_ID,
        "agent": policy.name,
        "diagnostic_seed": seed,
        "diagnostic_episodes": episodes,
        "diagnostic_decisions": decisions,
        "diagnostic_mean_return": float(values.mean()),
        "diagnostic_std_return": (
            float(values.std(ddof=1)) if len(values) > 1 else None
        ),
        "agreement_count": decisions - disagreements,
        "disagreement_count": disagreements,
        "agreement_rate": (
            (decisions - disagreements) / decisions if decisions else None
        ),
        "paired_payoff_difference_sum": difference_sum,
        "paired_payoff_difference_square_sum": difference_square_sum,
        # $\widehat{D}_c^{\mathrm{decision}}$ uses all decisions, including those where the policies agree.
        "paired_payoff_difference_per_decision": (
            difference_sum / decisions if decisions else None
        ),
        # $\widehat{D}_c^{\mathrm{round}}$ uses all dealt rounds, including those that require no decision.
        "paired_payoff_difference_per_round": difference_sum / episodes,
        "paired_payoff_difference_per_disagreement": (
            difference_sum / disagreements if disagreements else 0.0
        ),
        "positive_difference_count": positive_difference_count,
        "negative_difference_count": negative_difference_count,
        "positive_difference_rate": (
            positive_difference_count / decisions if decisions else None
        ),
        "negative_difference_rate": (
            negative_difference_count / decisions if decisions else None
        ),
        "zero_or_agreement_count": (
            decisions - positive_difference_count - negative_difference_count
        ),
        "state_cell_count": len(state_rows),
        "diagnostic_scope": scope,
        "reference_policy": "deck-matched basic strategy S17",
        "counterfactual_continuation_policy": "deck-matched basic strategy S17",
        "common_random_numbers": 1,
    }
    return DiagnosticEvaluation(summary=summary, state_cells=state_rows)
