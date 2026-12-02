"""Scientific plotting checks. Every value below is demonstration data only."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser

from blackjack_rl.analysis import plots


def write_demonstration_plot_tables(table_dir: Path) -> None:
    """Make deterministic artificial summaries for plotting tests.

    These tables are not simulations, estimates from training, or study
    results. They must never be copied into the
    manuscript's numerical results.
    """
    table_dir.mkdir(parents=True, exist_ok=True)

    def record(mean: float, radius: float = 0.012, *, mean_key: str = "mean", **keys):
        return {**keys, mean_key: mean, "ci95_low": mean - radius,
                "ci95_high": mean + radius, "n_seeds": 20}

    tables: dict[str, list[dict]] = {name: [] for name in (
        "capital_gamma_summary", "count_interaction_summary", "descriptive_performance",
        "learning_curve_summary", "diagnostic_seed_summary", "action_opportunity_summary",
        "opening_first_action_summary",
    )}
    for deck_index, deck in enumerate(plots.DECKS):
        for agent_index, agent in enumerate(plots.AGENTS):
            tables["capital_gamma_summary"].append(record(0.095 - 0.025 * agent_index + 0.018 * deck_index,
                                                        agent=agent, deck=deck))
            for condition_index, condition in enumerate(plots.CONDITIONS):
                tables["descriptive_performance"].append(record(
                    -0.16 + 0.019 * agent_index + 0.028 * condition_index - 0.013 * deck_index,
                    mean_key="mean_return", agent=agent, deck=deck, condition=condition, observation_mode="hidden"))
                modes = ["hidden"] + (["running_count"] if deck_index == 1 and condition_index in (0, 2) else [])
                for mode in modes:
                    for step in range(10_000, 200_001, 10_000):
                        mean = (-0.29 + (0.13 + 0.015 * agent_index + 0.025 * condition_index)
                                * (1 - np.exp(-step / 55_000)) + 0.006 * np.sin(step / 21_000 + agent_index))
                        if mode == "running_count":
                            mean += 0.015 * condition_index * (1 - np.exp(-step / 65_000))
                        tables["learning_curve_summary"].append(record(
                            mean, 0.018 - 0.005 * step / 200_000, mean_key="mean_return",
                            agent=agent, deck=deck, condition=condition, observation_mode=mode,
                            checkpoint_decisions=step))
            for condition, action, base in (
                (plots.CONDITIONS[1], "double", 0.11), (plots.CONDITIONS[2], "double", 0.15),
                (plots.CONDITIONS[2], "split", 0.32),
            ):
                tables["action_opportunity_summary"].append(record(
                    base + 0.065 * agent_index, 0.025, agent=agent, deck=deck,
                    condition=condition, action=action, statistic="use_given_legal_rate"))
        for condition_index, condition in enumerate(plots.CONDITIONS):
            tables["descriptive_performance"].append(record(
                -0.075 + 0.025 * condition_index - 0.01 * deck_index,
                mean_key="mean_return", agent="basic_strategy_s17", deck=deck,
                condition=condition, observation_mode="hidden"))
    for agent_index, agent in enumerate(plots.AGENTS):
        tables["count_interaction_summary"].append(record(-0.012 + 0.008 * agent_index, 0.009, agent=agent))
        for metric, mean, radius in (
            ("agreement_rate", 0.60 + 0.045 * agent_index, 0.02),
            ("paired_payoff_difference_per_round", 0.12 - 0.026 * agent_index, 0.012),
        ):
            tables["diagnostic_seed_summary"].append(record(mean, radius, metric=metric,
                agent=agent, deck="finite_6deck", condition=plots.CONDITIONS[2]))
        for condition_index, condition in enumerate(("C1", "C2", "C3")):
            tables["opening_first_action_summary"].append(record(
                0.045 - 0.006 * agent_index + 0.011 * condition_index, 0.006, agent=agent,
                oracle_condition=condition, statistic="opening_first_action_gap_per_round"))
    for name, rows in tables.items():
        with (table_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


@pytest.fixture
def table_dir(tmp_path: Path) -> Path:
    destination = tmp_path / "demonstration_tables"
    write_demonstration_plot_tables(destination)
    return destination


def test_all_ten_publication_figures_render_and_restore_style(table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    # File writing at test resolution; formal output is 600 dpi.
    monkeypatch.setattr(plots, "PNG_DPI", 72)
    monkeypatch.setitem(plt.rcParams, "mathtext.default", "regular")
    prior_size = plt.rcParams["font.size"]
    prior_figures = plt.get_fignums()
    plots.make_all_figures(table_dir=table_dir, figure_dir=tmp_path / "figures")
    assert len(list((tmp_path / "figures").glob("*.pdf"))) == 10
    assert len(list((tmp_path / "figures").glob("*.png"))) == 10
    assert all(path.stat().st_size > 1000 for path in (tmp_path / "figures").iterdir())
    assert plt.rcParams["font.size"] == prior_size
    assert plt.rcParams["mathtext.default"] == "regular"
    assert plt.get_fignums() == prior_figures


def test_negative_gamma_and_its_confidence_limits_are_plotted_faithfully(table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(plots, "_save", lambda fig, _path, _stem: captured.append(fig))
    plots.plot_capital_gamma(table_dir, tmp_path)
    first_axis = captured[0].axes[0]
    points = first_axis.containers[0].lines[0].get_xdata()
    np.testing.assert_allclose(points, [0.095, 0.070, 0.045, 0.020, -0.005, -0.030])
    # Horizontal bars are the actual reported lower and upper confidence limits.
    segments = first_axis.containers[0].lines[2][0].get_segments()
    for point, segment in zip(points, segments, strict=True):
        np.testing.assert_allclose(segment[:, 0], [point - 0.012, point + 0.012])
    assert captured[0].axes[0].get_xlim() == captured[0].axes[1].get_xlim()


def test_display_names_match_the_manuscript_across_all_figures(table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(plots, "_save", lambda fig, _path, _stem: captured.append(fig))
    plots.make_all_figures(table_dir=table_dir, figure_dir=tmp_path)
    assert len(captured) == 10
    labels = [text.get_text() for fig in captured for text in fig.texts]
    for fig in captured:
        for axis in fig.axes:
            labels.extend([axis.get_title(), axis.get_xlabel(), axis.get_ylabel()])
            labels.extend(tick.get_text() for tick in axis.get_xticklabels())
            labels.extend(tick.get_text() for tick in axis.get_yticklabels())
    assert any("Independent card draws" in label for label in labels)
    assert any("First-visit MC" in label for label in labels)
    assert not any("Infinite deck" in label or "Infinite-deck" in label for label in labels)
    assert "MC" not in labels


def test_figure_command_uses_existing_tables_without_modifying_them(table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    originals = {path.name: path.read_bytes() for path in table_dir.glob("*.csv")}
    monkeypatch.setattr(plots, "PNG_DPI", 72)
    output = tmp_path / "command_figures"
    plots.main(["--table-dir", str(table_dir), "--figure-dir", str(output)])
    assert len(list(output.glob("*.pdf"))) == 10
    assert len(list(output.glob("*.png"))) == 10
    assert originals == {path.name: path.read_bytes() for path in table_dir.glob("*.csv")}


@pytest.mark.parametrize("quantity,expected_glyphs", [
    ("capital_gamma", [0x1D6E4, 0x1D6E5, 0x1D6E5]),
    ("count_interaction", [0x1D6E5, 0x1D6E5]),
])
def test_variant_capitals_render_as_mathematical_italic_glyphs(quantity: str, expected_glyphs: list[int]) -> None:
    # Check the renderer's actual glyphs, not just the source-string spelling.
    parsed = MathTextParser("path").parse(
        plots._math_label(quantity),
        prop=FontProperties(math_fontfamily="dejavusans"),
    )
    actual = [glyph[2] for glyph in parsed.glyphs if glyph[2] in {0x1D6E4, 0x1D6E5}]
    assert actual == expected_glyphs
    assert not any(glyph[2] in {0x393, 0x394} for glyph in parsed.glyphs)
    assert all(glyph[0].get_char_index(glyph[2]) for glyph in parsed.glyphs)


@pytest.mark.parametrize("quantity,plot", [
    ("capital_gamma", plots.plot_capital_gamma),
    ("count_interaction", plots.plot_count_interaction),
    ("paired_payoff_difference_per_round", plots.plot_diagnostics),
    ("opening_first_action_gap_per_round", plots.plot_opening_benchmark),
])
def test_mathematical_axes_use_the_canonical_manuscript_labels(quantity, plot, table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    captured = []
    monkeypatch.setattr(plots, "_save", lambda fig, _path, _stem: captured.append(fig))
    plot(table_dir, tmp_path)
    labels = [text.get_text() for fig in captured for text in fig.texts]
    labels.extend(axis.get_xlabel() for fig in captured for axis in fig.axes)
    labels.extend(axis.get_ylabel() for fig in captured for axis in fig.axes)
    assert any(plots._math_label(quantity) in label for label in labels)


@pytest.mark.parametrize("tamper", ["missing", "duplicate", "incomplete_seeds", "nonfinite", "limits"])
def test_bad_figure_sources_fail_without_leaking_figures(table_dir: Path, tmp_path: Path, tamper: str) -> None:
    path = table_dir / "learning_curve_summary.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if tamper == "missing":
        rows.pop(0)
    elif tamper == "duplicate":
        rows.append(rows[0].copy())
    elif tamper == "incomplete_seeds":
        rows[0]["n_seeds"] = "19"
    elif tamper == "nonfinite":
        rows[0]["mean_return"] = "nan"
    else:
        rows[0]["ci95_low"] = "1"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    prior = plt.get_fignums()
    with pytest.raises(ValueError):
        plots.plot_learning_curves(table_dir, tmp_path)
    assert plt.get_fignums() == prior


def test_shared_bar_limits_include_second_panel_intervals(table_dir: Path, tmp_path: Path, monkeypatch) -> None:
    path = table_dir / "action_opportunity_summary.csv"
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[-1].update(mean="0.95", ci95_low="0.70", ci95_high="1.20")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    captured = []
    monkeypatch.setattr(plots, "_save", lambda fig, _path, _stem: captured.append(fig))
    plots.plot_action_use(table_dir, tmp_path)
    for axis in captured[0].axes:
        assert axis.get_xlim()[0] <= 0
        assert axis.get_xlim()[1] >= 1.20
