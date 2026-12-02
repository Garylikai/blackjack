"""Seed-level statistical analysis and publication-figure data preparation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from blackjack_rl.analysis.plots import FIGURE_STYLE_ID, PNG_DPI, make_all_figures
from blackjack_rl.experiments.conditions import (
    ANALYSIS_ID,
    PROTOCOL_ID,
    RUN_SEEDS,
)
from blackjack_rl.experiments.primary import (
    LEARNED_AGENTS,
    RunSpec,
    _write_rows,
    strict_json_loads,
)
from blackjack_rl.experiments.study import (
    environment_record,
    formal_specs,
    source_hashes,
    verify_source_identity,
)
from blackjack_rl.validation.opening_oracle import (
    CONDITION_NAMES,
    EXPECTED_STATE_COUNTS,
)

CONDITION_ORDER = (
    "hit_stand",
    "hit_stand_double",
    "hit_stand_double_split",
)
CONDITION_SHORT = {
    "hit_stand": "C1",
    "hit_stand_double": "C2",
    "hit_stand_double_split": "C3",
}
DECK_ORDER = ("infinite", "finite_6deck")
PRIMARY_FAMILY_SIZE = len(LEARNED_AGENTS) * len(DECK_ORDER)
DIAGNOSTIC_DECISION_TYPES = {
    "hit_stand": (
        "agreement",
        "hit_instead_of_stand",
        "stand_instead_of_hit",
    ),
    "hit_stand_double": (
        "agreement",
        "missed_double",
        "nonreference_double",
        "hit_instead_of_stand",
        "stand_instead_of_hit",
    ),
    "hit_stand_double_split": (
        "agreement",
        "missed_double",
        "nonreference_double",
        "missed_split",
        "nonreference_split",
        "hit_instead_of_stand",
        "stand_instead_of_hit",
    ),
}


def capital_gamma(
    estimated_delta_learner: float | Fraction, estimated_delta_basic: float | Fraction
) -> float:
    r"""Return $\widehat{\varGamma}_{f,d,s} = \widehat{\varDelta}_B(d,s) - \widehat{\varDelta}_L(f,d,s)$."""

    return float(estimated_delta_basic - estimated_delta_learner)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _number(row: dict[str, str], key: str) -> float:
    text = row.get(key, "")
    if text in {"", "None", "null"}:
        raise ValueError(f"missing numeric value {key!r}")
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"nonfinite numeric value {key!r}: {text!r}")
    return value


def _count(row: dict[str, str], key: str, *, positive: bool = False) -> int:
    """Reject fractional, negative, and nonfinite counts instead of truncating."""
    value = _number(row, key)
    if value != int(value) or value < (1 if positive else 0):
        raise ValueError(f"{key} must be a {'positive' if positive else 'nonnegative'} integer")
    return int(value)


def _finite_seed_array(values: Sequence[float] | np.ndarray, *, minimum: int = 2) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < minimum or not np.isfinite(array).all():
        raise ValueError(f"seed summaries require at least {minimum} finite scalar values")
    return array


def _return_fraction(row: dict[str, str]) -> Fraction:
    """Calculate payoff means exactly before forming signed contrasts.

    Formal exports contain total_net_return, an exact half-unit payoff
    total, and eval_episodes. Decimal mean-only fixtures
    are also supported.
    """
    _number(row, "mean_return")
    if row.get("total_net_return", "") not in {"", "None", "null"}:
        _number(row, "total_net_return")
        count = _number(row, "eval_episodes")
        if count <= 0 or count != int(count):
            raise ValueError("evaluation round count must be a positive integer")
        # $\widehat{J}_{f,d,c,s}$; exact arithmetic for a simulated estimate.
        estimated_mean_return = Fraction(row["total_net_return"]) / int(count)
        if not math.isclose(float(estimated_mean_return), _number(row, "mean_return"), rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("payoff total and mean return disagree")
        return estimated_mean_return
    return Fraction(row["mean_return"])


def _unique_index(
    rows: Iterable[dict[str, str]],
    keys: Sequence[str],
) -> dict[tuple[str, ...], dict[str, str]]:
    output: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key in output:
            raise ValueError(f"duplicate result key: {key}")
        output[key] = row
    return output


def capital_gamma_rows(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Construct seed-level estimated contrasts and export their three components."""

    index = _unique_index(
        results,
        ("observation_mode", "condition", "deck", "agent", "seed"),
    )
    rows: list[dict[str, Any]] = []
    for deck in DECK_ORDER:
        for agent in LEARNED_AGENTS:
            seeds = sorted(
                int(row["seed"])
                for row in results
                if row["observation_mode"] == "hidden"
                and row["condition"] == "hit_stand"
                and row["deck"] == deck
                and row["agent"] == agent
            )
            for seed in seeds:
                seed_text = str(seed)
                learner_c1 = _return_fraction(
                    index[("hidden", "hit_stand", deck, agent, seed_text)],
                )
                learner_c3 = _return_fraction(
                    index[
                        (
                            "hidden",
                            "hit_stand_double_split",
                            deck,
                            agent,
                            seed_text,
                        )
                    ],
                )
                basic_c1 = _return_fraction(
                    index[
                        (
                            "hidden",
                            "hit_stand",
                            deck,
                            "basic_strategy_s17",
                            seed_text,
                        )
                    ],
                )
                basic_c3 = _return_fraction(
                    index[
                        (
                            "hidden",
                            "hit_stand_double_split",
                            deck,
                            "basic_strategy_s17",
                            seed_text,
                        )
                    ],
                )
                # $\widehat{\varDelta}_L(f,d,s)$.
                estimated_delta_learner = learner_c3 - learner_c1
                # $\widehat{\varDelta}_B(d,s)$.
                estimated_delta_basic = basic_c3 - basic_c1
                # $\widehat{\varGamma}_{f,d,s}$.
                estimated_capital_gamma = capital_gamma(estimated_delta_learner, estimated_delta_basic)
                rows.append(
                    {
                        "protocol_id": PROTOCOL_ID,
                        "analysis_id": ANALYSIS_ID,
                        "agent": agent,
                        "deck": deck,
                        "seed": seed,
                        "learner_C1": float(learner_c1),
                        "learner_C3": float(learner_c3),
                        "basic_C1": float(basic_c1),
                        "basic_C3": float(basic_c3),
                        "delta_learner": float(estimated_delta_learner),
                        "delta_basic": float(estimated_delta_basic),
                        "capital_gamma": estimated_capital_gamma,
                    }
                )
    return rows


def action_step_rows(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    index = _unique_index(
        results,
        ("observation_mode", "condition", "deck", "agent", "seed"),
    )
    contrasts = (
        ("C2_minus_C1", "hit_stand", "hit_stand_double"),
        ("C3_minus_C2", "hit_stand_double", "hit_stand_double_split"),
        ("C3_minus_C1", "hit_stand", "hit_stand_double_split"),
    )
    output: list[dict[str, Any]] = []
    for deck in DECK_ORDER:
        for agent in LEARNED_AGENTS:
            for seed in RUN_SEEDS:
                seed_text = str(seed)
                for contrast, lower, upper in contrasts:
                    learner_lower = _return_fraction(
                        index[("hidden", lower, deck, agent, seed_text)],
                        )
                    learner_upper = _return_fraction(
                        index[("hidden", upper, deck, agent, seed_text)],
                        )
                    basic_lower = _return_fraction(
                        index[
                            (
                                "hidden",
                                lower,
                                deck,
                                "basic_strategy_s17",
                                seed_text,
                            )
                        ],
                        )
                    basic_upper = _return_fraction(
                        index[
                            (
                                "hidden",
                                upper,
                                deck,
                                "basic_strategy_s17",
                                seed_text,
                            )
                        ],
                        )
                    # $\widehat{\varDelta}_L$ for the named action-step contrast.
                    estimated_delta_learner = learner_upper - learner_lower
                    # $\widehat{\varDelta}_B$ for the named action-step contrast.
                    estimated_delta_basic = basic_upper - basic_lower
                    output.append(
                        {
                            "agent": agent,
                            "deck": deck,
                            "seed": seed,
                            "contrast": contrast,
                            "delta_learner": float(estimated_delta_learner),
                            "delta_basic": float(estimated_delta_basic),
                            "capital_gamma": capital_gamma(
                                estimated_delta_learner,
                                estimated_delta_basic,
                            ),
                        }
                    )
    return output


def _exact_sign_flip_p(values: np.ndarray) -> float:
    """Exact two-sided sign-flip p-value for at most 20 seed differences."""

    values = _finite_seed_array(values, minimum=0)
    values = values[values != 0.0]
    n = len(values)
    if n == 0:
        return 1.0
    if n > 20:
        raise ValueError("exact sign-flip implementation is limited to 20 values")
    # Scaling leaves the randomization test unchanged,
    # and avoids an absolute tolerance changing the $p$-value when the same data use different units.
    values = values / np.max(np.abs(values))
    observed = abs(float(values.mean()))
    tolerance = 64 * np.finfo(float).eps
    total = 1 << n
    exceedances = 0
    chunk = 65_536
    bit_positions = np.arange(n, dtype=np.uint64)
    for start in range(0, total, chunk):
        integers = np.arange(start, min(start + chunk, total), dtype=np.uint64)
        signs = ((integers[:, None] >> bit_positions) & 1).astype(np.int8) * 2 - 1
        permuted = np.abs(signs @ values / n)
        exceedances += int(np.count_nonzero(permuted >= observed - tolerance))
    return exceedances / total


def _seed_statistics(values: Sequence[float]) -> dict[str, Any]:
    array = _finite_seed_array(values)
    n = len(array)
    scale = float(np.max(np.abs(array)))
    scaled = array / scale if scale else array
    mean = float(scaled.mean()) * scale
    sd = float(scaled.std(ddof=1)) * scale
    se = sd / math.sqrt(n)
    critical = float(stats.t.ppf(0.975, n - 1))
    effectively_constant = bool(np.all(array == array[0]))
    if effectively_constant:
        # A zero sample variance makes the Studentized statistic undefined.
        # Keep the exact sign-based tests, but do not invent a $t$-test $p$-value.
        t_statistic = None
        t_p = None
    else:
        t_result = stats.ttest_1samp(scaled, popmean=0.0)
        t_statistic = float(t_result.statistic)
        t_p = float(t_result.pvalue)
    positives = int(np.count_nonzero(array > 0))
    negatives = int(np.count_nonzero(array < 0))
    nonzero = positives + negatives
    sign_p = float(stats.binomtest(positives, nonzero, 0.5).pvalue) if nonzero else 1.0
    shapiro_p = (
        float(stats.shapiro(scaled).pvalue)
        if 3 <= n <= 5000 and not effectively_constant
        else None
    )
    return {
        "n_seeds": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": mean - critical * se,
        "ci95_high": mean + critical * se,
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "positive_count": positives,
        "negative_count": negatives,
        "zero_count": n - nonzero,
        "t_statistic": t_statistic,
        "t_p_value": t_p,
        "t_test_defined": not effectively_constant,
        "exact_sign_flip_p_value": _exact_sign_flip_p(array),
        "exact_sign_test_p_value": sign_p,
        "shapiro_wilk_p_value": shapiro_p,
    }


def _descriptive_seed_statistics(values: Sequence[float]) -> dict[str, Any]:
    array = _finite_seed_array(values)
    n = len(array)
    scale = float(np.max(np.abs(array)))
    scaled = array / scale if scale else array
    mean = float(scaled.mean()) * scale
    sd = float(scaled.std(ddof=1)) * scale
    se = sd / math.sqrt(n)
    critical = float(stats.t.ppf(0.975, n - 1))
    return {
        "n_seeds": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "ci95_low": mean - critical * se,
        "ci95_high": mean + critical * se,
        "median": float(np.median(array)),
        "min": float(array.min()),
        "max": float(array.max()),
        "positive_count": int(np.count_nonzero(array > 0)),
        "negative_count": int(np.count_nonzero(array < 0)),
        "zero_count": int(np.count_nonzero(array == 0)),
    }


def _holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in p_values):
        raise ValueError("Holm adjustment requires finite p-values in [0, 1]")
    order = np.argsort(np.asarray(p_values, dtype=float))
    adjusted = np.empty(count, dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        candidate = (count - rank) * float(p_values[index])
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def grouped_statistics(
    rows: list[dict[str, Any]],
    *,
    group_keys: Sequence[str],
    value_key: str,
    adjust: bool = False,
    inference: bool = True,
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(float(row[value_key]))
    output: list[dict[str, Any]] = []
    for key in sorted(groups, key=lambda item: tuple(str(value) for value in item)):
        output.append(
            {
                **dict(zip(group_keys, key, strict=True)),
                "statistic": value_key,
                **(
                    _seed_statistics(groups[key])
                    if inference
                    else _descriptive_seed_statistics(groups[key])
                ),
            }
        )
    if adjust and inference:
        for source, target in (
            ("t_p_value", "t_p_value_holm"),
            ("exact_sign_flip_p_value", "exact_sign_flip_p_value_holm"),
            ("exact_sign_test_p_value", "exact_sign_test_p_value_holm"),
        ):
            # Keep the prespecified family size when a $t$ test is undefined.
            # A placeholder $p=1$ participates in adjustment but is exported as NA.
            adjusted = _holm_adjust([float(row[source]) if row[source] is not None else 1.0 for row in output])
            for row, value in zip(output, adjusted, strict=True):
                row[target] = value if row[source] is not None else None
    return output


def count_interaction_rows(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    r"""Return the running-count interaction $\widehat{I}_{f,s}$ for each seed."""

    index = _unique_index(
        results,
        ("observation_mode", "condition", "deck", "agent", "seed"),
    )
    output: list[dict[str, Any]] = []
    for agent in LEARNED_AGENTS:
        for seed in RUN_SEEDS:
            seed_text = str(seed)

            def value(
                mode: str,
                condition: str,
                *,
                agent_name: str = agent,
                run_seed: str = seed_text,
            ) -> Fraction:
                return _return_fraction(
                    index[
                        (
                            mode,
                            condition,
                            "finite_6deck",
                            agent_name,
                            run_seed,
                        )
                    ],
                )

            # $\widehat{\varDelta}_L^{\mathrm{base}}(f,s)$, with the finite-shoe index suppressed.
            estimated_delta_learner_base = value("hidden", "hit_stand_double_split") - value(
                "hidden", "hit_stand"
            )
            # $\widehat{\varDelta}_L^{\mathrm{count}}(f,s)$: the same estimated contrast with the public count.
            estimated_delta_learner_count = value(
                "running_count", "hit_stand_double_split"
            ) - value("running_count", "hit_stand")
            # $\widehat{I}_{f,s}$.
            estimated_count_interaction = estimated_delta_learner_count - estimated_delta_learner_base
            output.append(
                {
                    "agent": agent,
                    "seed": seed,
                    "delta_learner_base": float(estimated_delta_learner_base),
                    "delta_learner_count": float(estimated_delta_learner_count),
                    "count_interaction": float(estimated_count_interaction),
                }
            )
    return output


def descriptive_results(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in results:
        group_key: tuple[str, ...] = (
            row["observation_mode"],
            row["condition"],
            row["deck"],
            row["agent"],
        )
        groups[group_key].append(_number(row, "mean_return"))
    output = []
    for result_key, values in sorted(groups.items()):
        array = np.asarray(values, dtype=float)
        n = len(array)
        sd = float(array.std(ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n else 0.0
        critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
        output.append(
            {
                "observation_mode": result_key[0],
                "condition": result_key[1],
                "deck": result_key[2],
                "agent": result_key[3],
                "n_seeds": n,
                "mean_return": float(array.mean()),
                "sd_across_seeds": sd,
                "se_across_seeds": se,
                "ci95_low": float(array.mean()) - critical * se,
                "ci95_high": float(array.mean()) + critical * se,
            }
        )
    return output


def learning_curve_summary(curves: list[dict[str, str]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in curves:
        # Checkpoint estimate $\widehat{J}$.
        checkpoint_mean_return = _number(row, "independent_eval_mean_return")
        group_key: tuple[str, ...] = (
            row["observation_mode"],
            row["condition"],
            row["deck"],
            row["agent"],
            row["checkpoint_decisions"],
        )
        groups[group_key].append(checkpoint_mean_return)
    output = []
    for result_key, values in sorted(groups.items()):
        array = np.asarray(values, dtype=float)
        n = len(array)
        sd = float(array.std(ddof=1)) if n > 1 else 0.0
        se = sd / math.sqrt(n) if n else 0.0
        critical = float(stats.t.ppf(0.975, n - 1)) if n > 1 else 0.0
        mean = float(array.mean())
        output.append(
            {
                "observation_mode": result_key[0],
                "condition": result_key[1],
                "deck": result_key[2],
                "agent": result_key[3],
                "checkpoint_decisions": int(result_key[4]),
                "n_seeds": n,
                "mean_return": mean,
                "ci95_low": mean - critical * se,
                "ci95_high": mean + critical * se,
            }
        )
    return output


def diagnostic_summary(rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    metric_candidates = (
        "diagnostic_mean_return",
        "agreement_rate",
        "paired_payoff_difference_per_decision",
        "paired_payoff_difference_per_round",
        "positive_difference_rate",
        "negative_difference_rate",
    )
    output: list[dict[str, Any]] = []
    for metric in metric_candidates:
        available = [row for row in rows if row.get(metric, "") not in {"", "None"}]
        if not available:
            continue
        grouped = defaultdict(list)
        for row in available:
            grouped[(row["condition"], row["deck"], row["agent"])].append(
                _number(row, metric)
            )
        for key, values in sorted(grouped.items()):
            stats_row = _descriptive_seed_statistics(values)
            output.append(
                {
                    "condition": key[0],
                    "deck": key[1],
                    "agent": key[2],
                    "metric": metric,
                    **stats_row,
                }
            )
    return output


def diagnostic_decision_type_rows(
    state_cells: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Aggregate diagnostic cells by run and interpretable decision type."""

    run_totals: dict[tuple[str, str, str, int], tuple[int, int]] = {}
    groups: dict[tuple[str, str, str, int, str], dict[str, float]] = defaultdict(
        lambda: {
            "visits": 0.0,
            "disagreements": 0.0,
            "positive_difference_count": 0.0,
            "negative_difference_count": 0.0,
            "paired_payoff_difference_sum": 0.0,
        }
    )
    for row in state_cells:
        condition = row["condition"]
        if condition not in DIAGNOSTIC_DECISION_TYPES:
            raise ValueError(f"unknown diagnostic condition: {condition!r}")
        decision_type = row["error_type"]
        if decision_type not in DIAGNOSTIC_DECISION_TYPES[condition]:
            raise ValueError(
                f"unexpected decision type {decision_type!r} for {condition!r}"
            )
        run_key = (
            condition,
            row["deck"],
            row["agent"],
            int(row["seed"]),
        )
        # $n_{\mathrm{round},c}$.
        episodes = _count(row, "diagnostic_episodes", positive=True)
        # $n_{\mathrm{decision},c}$.
        decisions = _count(row, "diagnostic_decisions", positive=True)
        if episodes <= 0 or decisions <= 0:
            raise ValueError("diagnostic totals must be positive")
        if run_key in run_totals and run_totals[run_key] != (episodes, decisions):
            raise ValueError("diagnostic state cells contain inconsistent run totals")
        run_totals[run_key] = (episodes, decisions)

        group = groups[(*run_key, decision_type)]
        for name in (
            "visits",
            "disagreements",
            "positive_difference_count",
            "negative_difference_count",
            "paired_payoff_difference_sum",
        ):
            group[name] += (
                _number(row, name) if name == "paired_payoff_difference_sum"
                else _count(row, name)
            )

    output: list[dict[str, Any]] = []
    for run_key, (episodes, decisions) in sorted(run_totals.items()):
        total_visits = sum(groups[(*run_key, kind)]["visits"] for kind in DIAGNOSTIC_DECISION_TYPES[run_key[0]])
        if total_visits != decisions:
            raise ValueError("diagnostic state-cell visits do not reproduce the run total")
        total_disagreements = sum(
            groups[(*run_key, decision_type)]["disagreements"]
            for decision_type in DIAGNOSTIC_DECISION_TYPES[run_key[0]]
        )
        for decision_type in DIAGNOSTIC_DECISION_TYPES[run_key[0]]:
            group = groups[(*run_key, decision_type)]
            visits = int(group["visits"])
            disagreements = int(group["disagreements"])
            positive = int(group["positive_difference_count"])
            negative = int(group["negative_difference_count"])
            difference = float(group["paired_payoff_difference_sum"])
            if not 0 <= disagreements <= visits:
                raise ValueError("decision-type disagreements exceed visits")
            if positive < 0 or negative < 0 or positive + negative > disagreements:
                raise ValueError("invalid decision-type difference-sign counts")
            output.append(
                {
                    "condition": run_key[0],
                    "deck": run_key[1],
                    "agent": run_key[2],
                    "seed": run_key[3],
                    "decision_type": decision_type,
                    "diagnostic_episodes": episodes,
                    "diagnostic_decisions": decisions,
                    "visits": visits,
                    "disagreements": disagreements,
                    "positive_difference_count": positive,
                    "negative_difference_count": negative,
                    "visits_per_round": visits / episodes,
                    "visit_rate_per_decision": visits / decisions,
                    "disagreements_per_round": disagreements / episodes,
                    "disagreement_rate_per_decision": disagreements / decisions,
                    "share_of_run_disagreements": (
                        disagreements / total_disagreements
                        if total_disagreements
                        else 0.0
                    ),
                    "paired_payoff_difference_sum": difference,
                    "paired_payoff_difference_contribution_per_round": (
                        difference / episodes
                    ),
                }
            )
    return output


def diagnostic_decision_type_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize decision-type diagnostic rates across independent seeds."""

    output: list[dict[str, Any]] = []
    for metric in (
        "visits_per_round",
        "visit_rate_per_decision",
        "disagreements_per_round",
        "disagreement_rate_per_decision",
        "share_of_run_disagreements",
        "paired_payoff_difference_contribution_per_round",
    ):
        output.extend(
            grouped_statistics(
                rows,
                group_keys=(
                    "condition",
                    "deck",
                    "agent",
                    "decision_type",
                ),
                value_key=metric,
                adjust=False,
                inference=False,
            )
        )
    return output


def action_opportunity_rows(
    results: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Return seed-level use of each added action with its legal denominator."""

    output: list[dict[str, Any]] = []
    for row in results:
        if row["observation_mode"] != "hidden" or row["agent"] not in LEARNED_AGENTS:
            continue
        actions = {
            "hit_stand_double": ("double",),
            "hit_stand_double_split": ("double", "split"),
        }.get(row["condition"], ())
        if not actions:
            continue
        decisions = _count(row, "evaluation_transitions", positive=True)
        if decisions <= 0:
            raise ValueError("action-use analysis requires evaluation decisions")
        for action in actions:
            chosen = _count(row, f"{action}_count")
            legal = _count(row, f"{action}_legal_opportunity_count", positive=True)
            if not 0 <= chosen <= legal <= decisions:
                raise ValueError(
                    f"invalid {action} chosen/legal counts for "
                    f"{row['agent']}/{row['deck']}/seed {row['seed']}"
                )
            output.append(
                {
                    "agent": row["agent"],
                    "deck": row["deck"],
                    "condition": row["condition"],
                    "seed": int(row["seed"]),
                    "action": action,
                    "evaluation_decisions": decisions,
                    "chosen_count": chosen,
                    "legal_opportunity_count": legal,
                    "action_rate_per_decision": chosen / decisions,
                    "legal_opportunity_rate_per_decision": legal / decisions,
                    "use_given_legal_rate": chosen / legal,
                }
            )
    return output


def action_opportunity_summary(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for metric in (
        "evaluation_decisions",
        "chosen_count",
        "legal_opportunity_count",
        "action_rate_per_decision",
        "legal_opportunity_rate_per_decision",
        "use_given_legal_rate",
    ):
        output.extend(
            grouped_statistics(
                rows,
                group_keys=("agent", "deck", "condition", "action"),
                value_key=metric,
                adjust=False,
                inference=False,
            )
        )
    return output


def opening_benchmark_summary(
    rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Summarize exact first-action results across the 20 run seeds."""

    output: list[dict[str, Any]] = []
    for metric in (
        "opening_first_action_gap_per_round",
        "opening_first_action_gap_given_decision",
        "optimal_first_action_rate",
    ):
        output.extend(
            grouped_statistics(
                rows,
                group_keys=("condition", "oracle_condition", "agent"),
                value_key=metric,
                adjust=False,
                inference=False,
            )
        )
    return output


def runtime_summary(results: list[dict[str, str]]) -> list[dict[str, Any]]:
    metrics = (
        "wall_clock_train_seconds",
        "wall_clock_eval_seconds",
        "wall_clock_diagnostic_seconds",
        "wall_clock_opening_benchmark_seconds",
        "wall_clock_total_seconds",
    )
    groups: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in results:
        groups[(row["observation_mode"], row["deck"], row["agent"])].append(row)
    output = []
    for key, rows in sorted(groups.items()):
        record: dict[str, Any] = {
            "observation_mode": key[0],
            "deck": key[1],
            "agent": key[2],
            "n_runs": len(rows),
        }
        for metric in metrics:
            values = [
                float(row[metric])
                for row in rows
                if row.get(metric, "") not in {"", "None"}
            ]
            record[f"{metric}_median"] = float(np.median(values)) if values else None
            record[f"{metric}_total"] = float(np.sum(values)) if values else None
        output.append(record)
    return output


def verify_analysis_inputs(run_dir: Path) -> None:
    """Refuse changed or unverified exports before creating publication outputs."""
    verify_source_identity(run_dir)
    export_dir = run_dir / "exports"
    manifest = strict_json_loads(
        (export_dir / "export_manifest.json").read_text(encoding="utf-8")
    )
    if manifest.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("export protocol identifier differs from the analysis code")
    for name in (
        "run_results.csv", "learning_curves.csv", "diagnostic_summary.csv",
        "diagnostic_state_cells.csv", "opening_first_action_summary.csv",
        "opening_first_action_states.csv",
    ):
        actual = hashlib.sha256((export_dir / name).read_bytes()).hexdigest()
        if actual != manifest.get("sha256", {}).get(name):
            raise ValueError(f"export checksum is missing or changed: {name}")


def _verify_export_rows(
    results: list[dict[str, str]], curves: list[dict[str, str]],
    diagnostics: list[dict[str, str]], cells: list[dict[str, str]],
    opening_rows: list[dict[str, str]], opening_states: list[dict[str, str]],
) -> None:
    """Check every seed/task/checkpoint before producing publication summaries."""
    context_keys = ("observation_mode", "condition", "deck", "agent", "seed")
    specs = formal_specs()
    spec_index: dict[tuple[str, ...], RunSpec] = {
        (spec.observation_mode, spec.condition, spec.deck, spec.agent, str(spec.seed)): spec
        for spec in specs
    }
    learned_specs = {key: spec for key, spec in spec_index.items() if spec.agent in LEARNED_AGENTS}
    diagnostic_specs = {key: spec for key, spec in learned_specs.items() if spec.observation_mode == "hidden"}
    opening_specs = {key: spec for key, spec in diagnostic_specs.items() if spec.deck == "infinite"}
    expected_curves = {
        (*key, str(step)) for key, spec in learned_specs.items()
        for step in range(spec.curve_interval, spec.transition_budget + 1, spec.curve_interval)
    }
    for name, rows, keys, expected in (
        ("final results", results, context_keys, set(spec_index)),
        ("learning curves", curves, (*context_keys, "checkpoint_decisions"), expected_curves),
        ("diagnostic summaries", diagnostics, context_keys, set(diagnostic_specs)),
        ("opening summaries", opening_rows, context_keys, set(opening_specs)),
    ):
        index = _unique_index(rows, keys)
        if set(index) != expected or any(row.get("protocol_id") != PROTOCOL_ID for row in rows):
            raise ValueError(f"{name} do not match the complete formal manifest")

    for row in results:
        key = tuple(row[name] for name in context_keys)
        if _count(row, "eval_episodes", positive=True) != spec_index[key].eval_episodes:
            raise ValueError("final evaluation round count differs from the protocol")
        if "total_net_return" not in row:
            raise ValueError("formal exports require payoff totals")
        _return_fraction(row)
    for row in curves:
        key = tuple(row[name] for name in context_keys)
        spec = learned_specs[key]
        if _count(row, "independent_eval_episodes", positive=True) != spec.curve_eval_episodes:
            raise ValueError("checkpoint evaluation round count differs from the protocol")
        total = _number(row, "independent_eval_total_net_return")
        mean = _number(row, "independent_eval_mean_return")
        if not math.isclose(total / spec.curve_eval_episodes, mean, rel_tol=0, abs_tol=1e-12):
            raise ValueError("checkpoint payoff total and mean return disagree")
    cell_runs = {tuple(row[name] for name in context_keys) for row in cells}
    if cell_runs != set(diagnostic_specs):
        raise ValueError("diagnostic state cells omit or add formal runs")
    # Cell counts and denominators are checked before any category aggregation.
    diagnostic_decision_type_rows(cells)

    state_counts: dict[tuple[str, ...], int] = defaultdict(int)
    state_index = _unique_index(opening_states, (*context_keys, "encoded_state"))
    for key in state_index:
        state_counts[key[:-1]] += 1
    if set(state_counts) != set(opening_specs):
        raise ValueError("opening state rows omit or add formal runs")
    for key, spec in opening_specs.items():
        if state_counts[key] != EXPECTED_STATE_COUNTS[CONDITION_NAMES[spec.condition]]:
            raise ValueError("opening state rows are incomplete")


def analyze(run_dir: Path) -> None:
    verify_analysis_inputs(run_dir)
    export_dir = run_dir / "exports"
    table_dir = run_dir / "analysis" / "tables"
    figure_dir = run_dir / "analysis" / "figures"
    results = _read_csv(export_dir / "run_results.csv")
    curves = _read_csv(export_dir / "learning_curves.csv")
    diagnostics = _read_csv(export_dir / "diagnostic_summary.csv")
    diagnostic_cells = _read_csv(export_dir / "diagnostic_state_cells.csv")
    opening_rows = _read_csv(export_dir / "opening_first_action_summary.csv")
    opening_states = _read_csv(export_dir / "opening_first_action_states.csv")
    _verify_export_rows(results, curves, diagnostics, diagnostic_cells, opening_rows, opening_states)
    export_manifest = strict_json_loads((export_dir / "export_manifest.json").read_text(encoding="utf-8"))
    for name, rows in (
        ("run_results", results), ("learning_curves", curves),
        ("diagnostic_summary", diagnostics), ("diagnostic_state_cells", diagnostic_cells),
        ("opening_first_action_summary", opening_rows), ("opening_first_action_states", opening_states),
    ):
        if export_manifest.get("row_counts", {}).get(name) != len(rows):
            raise ValueError(f"export manifest row count differs from {name}")

    # $\widehat{\varGamma}_{f,d,s}$.
    estimated_capital_gamma_by_seed = capital_gamma_rows(results)
    # The mean field is $\widehat{\varGamma}_{f,d}$, the average of the seed estimates.
    estimated_capital_gamma_statistics = grouped_statistics(
        estimated_capital_gamma_by_seed,
        group_keys=("agent", "deck"),
        value_key="capital_gamma",
        adjust=True,
    )
    steps = action_step_rows(results)
    step_stats = grouped_statistics(
        steps,
        group_keys=("contrast", "agent", "deck"),
        value_key="capital_gamma",
        adjust=False,
    )
    # $\widehat{I}_{f,s}$.
    estimated_count_interaction_by_seed = count_interaction_rows(results)
    # The mean field is $\widehat{I}_f$, the average of the seed estimates.
    estimated_count_interaction_statistics = grouped_statistics(
        estimated_count_interaction_by_seed,
        group_keys=("agent",),
        value_key="count_interaction",
        adjust=True,
    )
    opportunity_rows = action_opportunity_rows(results)
    opportunity_stats = action_opportunity_summary(opportunity_rows)
    opening_stats = opening_benchmark_summary(opening_rows)
    decision_type_rows = diagnostic_decision_type_rows(diagnostic_cells)
    decision_type_stats = diagnostic_decision_type_summary(decision_type_rows)
    tables: dict[str, list[dict[str, Any]]] = {
        "capital_gamma_by_seed.csv": estimated_capital_gamma_by_seed,
        "capital_gamma_summary.csv": estimated_capital_gamma_statistics,
        "action_step_by_seed.csv": steps,
        "action_step_summary.csv": step_stats,
        "count_interaction_by_seed.csv": estimated_count_interaction_by_seed,
        "count_interaction_summary.csv": estimated_count_interaction_statistics,
        "descriptive_performance.csv": descriptive_results(results),
        "learning_curve_summary.csv": learning_curve_summary(curves),
        "diagnostic_seed_summary.csv": diagnostic_summary(diagnostics),
        "diagnostic_decision_type_by_seed.csv": decision_type_rows,
        "diagnostic_decision_type_summary.csv": decision_type_stats,
        "action_opportunity_by_seed.csv": opportunity_rows,
        "action_opportunity_summary.csv": opportunity_stats,
        "opening_first_action_by_seed.csv": opening_rows,
        "opening_first_action_summary.csv": opening_stats,
        "runtime_summary.csv": runtime_summary(results),
    }
    for filename, rows in tables.items():
        _write_rows(rows, str(table_dir / filename))
    make_all_figures(table_dir=table_dir, figure_dir=figure_dir)

    hashes: dict[str, str] = {}
    for path in sorted((run_dir / "analysis").rglob("*")):
        if path.is_file() and path.name != "analysis_manifest.json":
            hashes[path.relative_to(run_dir).as_posix()] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    manifest = {
        "protocol_id": PROTOCOL_ID,
        "analysis_id": ANALYSIS_ID,
        "analysis_source_hashes": source_hashes(),
        "analysis_environment": environment_record(),
        "input_sha256": {
            **export_manifest["sha256"],
            "export_manifest.json": hashlib.sha256(
                (export_dir / "export_manifest.json").read_bytes()
            ).hexdigest(),
            "protocol/protocol.json": hashlib.sha256(
                (run_dir / "protocol" / "protocol.json").read_bytes()
            ).hexdigest(),
        },
        "figure_style_id": FIGURE_STYLE_ID,
        "figure_png_dpi": PNG_DPI,
        "capital_gamma_definition": "delta_basic - delta_learner",
        # Hats identify finite-simulation estimates in the manuscript notation.
        "notation": {
            "delta_learner": r"$\widehat{\varDelta}_L(f,d,s)$: estimated learner C3 minus C1",
            "delta_basic": r"$\widehat{\varDelta}_B(d,s)$: estimated basic-strategy C3 minus C1",
            "capital_gamma": r"$\widehat{\varGamma}_{f,d,s}$: delta_basic minus delta_learner",
            "count_interaction": r"$\widehat{I}_{f,s}$: delta_learner_count minus delta_learner_base",
            "delta_learner_base": r"$\widehat{\varDelta}_L^{\mathrm{base}}(f,s)$: estimated finite-shoe C3 minus C1",
            "delta_learner_count": r"$\widehat{\varDelta}_L^{\mathrm{count}}(f,s)$: estimated finite-shoe C3 minus C1 with the count",
            "paired_payoff_difference": r"$D_{c,k}$: basic-action minus learned-action branch payoff",
            "paired_payoff_difference_per_round": r"$\widehat{D}_c^{\mathrm{round}}$: sum divided by all diagnostic rounds",
            "paired_payoff_difference_per_decision": r"$\widehat{D}_c^{\mathrm{decision}}$: sum divided by all diagnostic decisions",
            "opening_first_action_gap_per_round": r"$\overline{g}_c$: probability-weighted exact opening gap per dealt round",
        },
        "summary_notation": {
            "capital_gamma_summary.mean": r"$\widehat{\varGamma}_{f,d}$: average of seed-level capital_gamma estimates",
            "count_interaction_summary.mean": r"$\widehat{I}_f$: average of seed-level count_interaction estimates",
        },
        "diagnostic_scope": {
            "infinite": "complete-policy difference in expectation",
            "finite_6deck": "current round only; not the complete-policy return gap",
        },
        "primary_family_size": PRIMARY_FAMILY_SIZE,
        "inferential_unit": "seed",
        "tests": {
            "mean": "one-sample t test and exact sign-flip test",
            "direction": "exact two-sided binomial sign test",
            "normality_diagnostic": "Shapiro-Wilk; not used to select a test",
            "multiplicity": "Holm adjustment within each prespecified family",
        },
        "sha256": hashes,
    }
    path = run_dir / "analysis" / "analysis_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    args = parser.parse_args()
    analyze(args.run_dir)


if __name__ == "__main__":
    main()
