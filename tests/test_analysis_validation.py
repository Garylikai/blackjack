"""Regression checks for statistical units, integer counts and complete exports."""

from __future__ import annotations

import csv
import hashlib
import json
from fractions import Fraction
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from scipy import stats

from blackjack_rl.analysis import study as analysis
from blackjack_rl.analysis.study import (
    _count,
    _descriptive_seed_statistics,
    _exact_sign_flip_p,
    _holm_adjust,
    _return_fraction,
    _seed_statistics,
    _verify_export_rows,
    action_opportunity_rows,
    diagnostic_decision_type_rows,
    grouped_statistics,
)
from blackjack_rl.experiments import study
from blackjack_rl.experiments.primary import LEARNED_AGENTS, _write_rows
from blackjack_rl.experiments.study import formal_specs
from blackjack_rl.validation.opening_oracle import CONDITION_NAMES


@pytest.mark.parametrize("scale", [1.0, 1e-16, 1e-160, 1e160])
def test_statistical_tests_do_not_depend_on_measurement_units(scale: float) -> None:
    values = np.array([1.0, 2.0, 3.0])
    actual = _seed_statistics(values * scale)
    assert actual["exact_sign_flip_p_value"] == 0.25
    assert actual["t_p_value"] == pytest.approx(stats.ttest_1samp(values, 0).pvalue)
    assert actual["mean"] / scale == pytest.approx(2.0)
    assert actual["sd"] / scale == pytest.approx(1.0)
    descriptive = _descriptive_seed_statistics(values * scale)
    assert descriptive["sd"] / scale == pytest.approx(1.0)


@pytest.mark.parametrize("values", [[1, -2, 3, 0], [-3, 1, 1, 1], [0, 0], [1, 2]])
def test_exact_sign_flip_matches_direct_enumeration(values: list[float]) -> None:
    nonzero = np.asarray([value for value in values if value != 0.0], dtype=float)
    if not len(nonzero):
        expected = 1.0
    else:
        observed = abs(sum(nonzero))
        expected = sum(abs(sum(sign * value for sign, value in zip(signs, nonzero, strict=True))) >= observed
                       for signs in product((-1, 1), repeat=len(nonzero))) / (2 ** len(nonzero))
    assert _exact_sign_flip_p(np.asarray(values)) == expected


def test_exact_sign_flip_crosses_its_chunk_boundary() -> None:
    assert _exact_sign_flip_p(np.ones(20)) == 2 / (2 ** 20)


@pytest.mark.parametrize("values", [[1, np.nan], [np.inf, 1], [[1, 2], [3, 4]]])
@pytest.mark.parametrize("function", [_seed_statistics, _descriptive_seed_statistics, _exact_sign_flip_p])
def test_statistics_reject_nonfinite_or_nonscalar_values(values: list, function) -> None:
    with pytest.raises(ValueError):
        function(values)


def test_holm_adjustment_matches_a_known_unsorted_example() -> None:
    assert _holm_adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])


@pytest.mark.parametrize("value", ["1.5", "-1", "NaN", "Infinity"])
def test_integer_counts_are_not_silently_truncated(value: str) -> None:
    with pytest.raises(ValueError):
        _count({"count": value}, "count")


def test_payoff_total_must_agree_with_the_mean() -> None:
    with pytest.raises(ValueError, match="disagree"):
        _return_fraction({"mean_return": "0.1", "total_net_return": "0", "eval_episodes": "20000"})


def test_legal_opportunities_cannot_exceed_the_number_of_decisions() -> None:
    row = {"observation_mode": "hidden", "agent": "mc", "deck": "infinite",
           "condition": "hit_stand_double", "seed": "1001", "evaluation_transitions": "10",
           "double_count": "1", "double_legal_opportunity_count": "11"}
    with pytest.raises(ValueError, match="chosen/legal"):
        action_opportunity_rows([row])


def test_cell_visits_must_reproduce_the_total_decisions() -> None:
    cell = {"condition": "hit_stand", "deck": "infinite", "agent": "mc", "seed": "1001",
            "error_type": "agreement", "diagnostic_episodes": "10", "diagnostic_decisions": "20",
            "visits": "19", "disagreements": "0", "positive_difference_count": "0",
            "negative_difference_count": "0", "paired_payoff_difference_sum": "0"}
    with pytest.raises(ValueError, match="visits"):
        diagnostic_decision_type_rows([cell])


@pytest.mark.parametrize("tamper", ["missing_curve", "duplicate_curve", "wrong_total", "unexpected_diagnostic"])
def test_complete_result_rows_cannot_hide_incomplete_side_tables(tamper: str) -> None:
    spec = next(s for s in formal_specs() if s.agent == "mc" and s.observation_mode == "running_count")
    context = {"observation_mode": spec.observation_mode, "condition": spec.condition,
               "deck": spec.deck, "agent": spec.agent, "seed": str(spec.seed),
               "protocol_id": spec.protocol_id}
    results = [{**context, "mean_return": "0.1", "eval_episodes": str(spec.eval_episodes),
                "total_net_return": str(spec.eval_episodes / 10)}]
    curves = [{**context, "checkpoint_decisions": str(step), "independent_eval_mean_return": "0.1",
               "independent_eval_episodes": str(spec.curve_eval_episodes),
               "independent_eval_total_net_return": str(spec.curve_eval_episodes / 10)}
              for step in range(spec.curve_interval, spec.transition_budget + 1, spec.curve_interval)]
    with patch("blackjack_rl.analysis.study.formal_specs", return_value=[spec]):
        _verify_export_rows(results, curves, [], [], [], [])
        diagnostics = []
        if tamper == "missing_curve":
            curves.pop()
        elif tamper == "duplicate_curve":
            curves.append(curves[0].copy())
        elif tamper == "wrong_total":
            curves[0]["independent_eval_total_net_return"] = "0"
        else:
            diagnostics.append(context)
        with pytest.raises(ValueError):
            _verify_export_rows(results, curves, diagnostics, [], [], [])


@pytest.mark.parametrize("value", [0.0, 0.01])
def test_zero_variance_has_no_defined_t_test(value: float) -> None:
    result = _seed_statistics([value] * 20)
    assert result["t_test_defined"] is False
    assert result["t_statistic"] is None
    assert result["t_p_value"] is None
    assert result["exact_sign_flip_p_value"] == (1.0 if value == 0 else 2 / 2**20)


def test_missing_t_test_does_not_shrink_the_holm_family() -> None:
    rows = [{"agent": name, "value": value} for name, values in
            [("constant", [0.0, 0.0, 0.0]), ("variable", [1.0, 2.0, 3.0])]
            for value in values]
    result = grouped_statistics(rows, group_keys=("agent",), value_key="value", adjust=True)
    index = {row["agent"]: row for row in result}
    assert index["constant"]["t_p_value_holm"] is None
    assert index["variable"]["t_p_value_holm"] == pytest.approx(2 * stats.ttest_1samp([1,2,3],0).pvalue)


def _write_complete_analysis_fixture(root: Path) -> None:
    """Build artificial arithmetic and coverage fixtures for tests.

    Every seed has learner improvement 0.08, basic improvement 0.12, and
    count improvement 0.10. The estimated primary contrast is 0.04 and
    the estimated count interaction is 0.02, independently of
    the analysis functions.
    """
    tables: dict[str, list[dict]] = {name: [] for name in (
        "run_results", "learning_curves", "diagnostic_summary",
        "diagnostic_state_cells", "opening_first_action_summary",
        "opening_first_action_states",
    )}
    oracle_states = {
        condition: json.loads((root / f"protocol/opening_oracle/exact_openings_{short.lower()}.json").read_text())["rows"]
        for condition, short in CONDITION_NAMES.items()
    }
    for spec in formal_specs():
        context = {key: getattr(spec, key) for key in (
            "protocol_id", "observation_mode", "condition", "deck", "agent", "seed",
        )}
        condition_index = tuple(CONDITION_NAMES).index(spec.condition)
        offset = Fraction(spec.seed - 1001, 4_000)
        if spec.agent == "basic_strategy_s17":
            mean = Fraction(-1, 10) + condition_index * Fraction(3, 50) + offset
        elif spec.agent in LEARNED_AGENTS:
            mean = Fraction(-1, 5) + condition_index * Fraction(1, 25) + offset
            if spec.observation_mode == "running_count":
                mean += Fraction(1, 50) + condition_index * Fraction(1, 100)
        else:
            mean = Fraction(-2, 5) + offset
        result = {
            **context, "mean_return": float(mean), "eval_episodes": spec.eval_episodes,
            "total_net_return": float(mean * spec.eval_episodes),
            "evaluation_transitions": spec.eval_episodes,
            "double_count": 100 if condition_index else 0,
            "double_legal_opportunity_count": 16_000 if condition_index else 0,
            "split_count": 10 if condition_index == 2 else 0,
            "split_legal_opportunity_count": 1_000 if condition_index == 2 else 0,
            "wall_clock_train_seconds": 1.0 if spec.agent in LEARNED_AGENTS else 0.0,
            "wall_clock_eval_seconds": 1.0,
        }
        tables["run_results"].append(result)
        if spec.agent not in LEARNED_AGENTS:
            continue
        for step in range(spec.curve_interval, spec.transition_budget + 1, spec.curve_interval):
            tables["learning_curves"].append({
                **context, "checkpoint_decisions": step,
                "independent_eval_episodes": spec.curve_eval_episodes,
                "independent_eval_mean_return": float(mean),
                "independent_eval_total_net_return": float(mean * spec.curve_eval_episodes),
            })
        if spec.observation_mode != "hidden":
            continue
        tables["diagnostic_summary"].append({
            **context, "diagnostic_mean_return": float(mean), "agreement_rate": 1.0,
            "paired_payoff_difference_per_decision": 0.0,
            "paired_payoff_difference_per_round": 0.0,
            "positive_difference_rate": 0.0, "negative_difference_rate": 0.0,
        })
        tables["diagnostic_state_cells"].append({
            **context, "error_type": "agreement",
            "diagnostic_episodes": 5_000, "diagnostic_decisions": 5_000,
            "visits": 5_000, "disagreements": 0,
            "positive_difference_count": 0, "negative_difference_count": 0,
            "paired_payoff_difference_sum": 0.0,
        })
        if spec.deck == "infinite":
            tables["opening_first_action_summary"].append({
                **context, "oracle_condition": CONDITION_NAMES[spec.condition],
                "opening_first_action_gap_per_round": 0.0,
                "opening_first_action_gap_given_decision": 0.0,
                "optimal_first_action_rate": 1.0,
            })
            for row in oracle_states[spec.condition]:
                tables["opening_first_action_states"].append({
                    **context, "encoded_state": row["encoded_state"],
                })
    export_dir = root / "exports"
    for name, rows in tables.items():
        _write_rows(rows, str(export_dir / f"{name}.csv"))
    (export_dir / "export_manifest.json").write_text(json.dumps({
        "protocol_id": study.PROTOCOL_ID,
        "row_counts": {name: len(rows) for name, rows in tables.items()},
        "sha256": {f"{name}.csv": hashlib.sha256((export_dir / f"{name}.csv").read_bytes()).hexdigest() for name in tables},
    }))


def test_full_manifest_analysis_preserves_contrasts_and_records_provenance(
    tmp_path: Path, monkeypatch,
) -> None:
    study.prepare_run_directory(tmp_path)
    _write_complete_analysis_fixture(tmp_path)
    rendered = []
    # The renderer has its own ten-figure tests.
    # This test exercises the complete input/analysis path and the handoff of its sixteen tables.
    monkeypatch.setattr(analysis, "make_all_figures", lambda **kwargs: rendered.append(kwargs))
    analysis.analyze(tmp_path)
    assert len(rendered) == 1
    table_dir = tmp_path / "analysis/tables"
    assert len(list(table_dir.glob("*.csv"))) == 16

    def read(name: str):
        with (table_dir / name).open(newline="") as stream:
            return list(csv.DictReader(stream))

    primary = read("capital_gamma_by_seed.csv")
    assert len(primary) == 240
    assert all(float(row["delta_learner"]) == 0.08 for row in primary)
    assert all(float(row["delta_basic"]) == 0.12 for row in primary)
    assert all(float(row["capital_gamma"]) == 0.04 for row in primary)
    primary_summary = read("capital_gamma_summary.csv")
    assert len(primary_summary) == 12
    assert all(row["n_seeds"] == "20" and row["positive_count"] == "20" for row in primary_summary)
    count = read("count_interaction_by_seed.csv")
    assert len(count) == 120
    assert all(float(row["count_interaction"]) == 0.02 for row in count)
    assert all(row["n_seeds"] == "20" for row in read("learning_curve_summary.csv"))
    manifest = json.loads((tmp_path / "analysis/analysis_manifest.json").read_text())
    for field in ("delta_learner", "delta_basic", "capital_gamma", "count_interaction"):
        assert "\\widehat" in manifest["notation"][field]
    assert "capital_gamma_summary.mean" in manifest["summary_notation"]
    assert "count_interaction_summary.mean" in manifest["summary_notation"]
    inputs = json.loads((tmp_path / "exports/export_manifest.json").read_text())
    assert manifest["analysis_source_hashes"] == study.source_hashes()
    assert manifest["analysis_environment"]["packages"] == study.environment_record()["packages"]
    for name, digest in inputs["sha256"].items():
        assert manifest["input_sha256"][name] == digest
    for name in ("exports/export_manifest.json", "protocol/protocol.json"):
        key = "export_manifest.json" if name.startswith("exports/") else name
        assert manifest["input_sha256"][key] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
