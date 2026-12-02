"""Draw publication figures from unchanged, verified seed summaries.

Design inspiration: figures4papers' minimalist axes, consistent
typography and semantic colors. This is an independent Matplotlib
implementation; no upstream code, assets, or extra plotting
dependency is bundled.
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable, Sequence
from functools import wraps
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

AGENTS = ("mc", "off_policy_mc", "sarsa", "q_learning", "dqn", "ppo")
AGENT_LABELS = {
    "mc": "First-visit MC", "off_policy_mc": "Off-policy MC", "sarsa": "SARSA",
    "q_learning": "Q-learning", "dqn": "DQN", "ppo": "PPO",
    "basic_strategy_s17": "Basic strategy",
}
CONDITIONS = ("hit_stand", "hit_stand_double", "hit_stand_double_split")
CONDITION_LABELS = dict(zip(CONDITIONS, ("C1", "C2", "C3"), strict=True))
DECKS = ("infinite", "finite_6deck")
DECK_LABELS = {"infinite": "Independent card draws", "finite_6deck": "Finite six-deck shoe"}
COLORS = {"C1": "#3775BA", "C2": "#B64342", "C3": "#27835D"}
LINESTYLES = {"C1": "-", "C2": "--", "C3": "-."}
FIGURE_STYLE_ID = "publication"
PNG_DPI = 600
# Keep manuscript commands as the single source for mathematical axis labels.
MANUSCRIPT_MATH_LABELS = {
    "capital_gamma": r"$\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$",
    "count_interaction": r"$\widehat{I}=\widehat{\varDelta}_L^{\mathrm{count}}-\widehat{\varDelta}_L^{\mathrm{base}}$",
    "paired_payoff_difference_per_round": r"$\widehat{D}_c^{\mathrm{round}}$",
    "opening_first_action_gap_per_round": r"$\overline{g}_c$",
}
# Matplotlib uses bundled STIX italic Greek glyphs for the manuscript.
# This mapping preserves the mathematical labels without requiring a system LaTeX installation.
# Text labels use the bundled DejaVu Sans font.
MANUSCRIPT_MATH_GLYPHS = {
    r"\varGamma": "\N{MATHEMATICAL ITALIC CAPITAL GAMMA}",
    r"\varDelta": "\N{MATHEMATICAL ITALIC CAPITAL DELTA}",
}
# Journal-width canvases; sizes are inches, fonts are points at final size.
PUBLICATION_STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False,
    "axes.linewidth": 0.7, "lines.linewidth": 1.5,
    "lines.markersize": 4, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "text.usetex": False,
    "mathtext.fontset": "dejavusans", "mathtext.fallback": "stix",
    "mathtext.default": "it",
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def _math_label(quantity: str) -> str:
    """Render a canonical manuscript formula using supported italic glyphs."""
    label = MANUSCRIPT_MATH_LABELS[quantity]
    for command, glyph in MANUSCRIPT_MATH_GLYPHS.items():
        label = label.replace(command, glyph)
    return label


def _publication_plot(
    function: Callable[[Path, Path], None],
) -> Callable[[Path, Path], None]:
    """Apply style locally and close new figures even if validation fails."""
    @wraps(function)
    def wrapped(table_dir: Path, figure_dir: Path) -> None:
        prior_figures = set(plt.get_fignums())
        with plt.rc_context(PUBLICATION_STYLE):
            try:
                function(table_dir, figure_dir)
            finally:
                for number in set(plt.get_fignums()) - prior_figures:
                    plt.close(number)
    return wrapped


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty figure source: {path.name}")
    return rows


def _index(
    rows: Sequence[dict[str, str]], keys: Sequence[str],
) -> dict[tuple[str, ...], dict[str, str]]:
    index: dict[tuple[str, ...], dict[str, str]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        if key in index:
            raise ValueError(f"duplicate figure-source key: {key}")
        index[key] = row
    return index


def _intervals(
    rows: Sequence[dict[str, str]], mean_key: str = "mean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Each point is an average over seeds, not over individual decisions.
    mean = np.asarray([float(row[mean_key]) for row in rows])
    low = np.asarray([float(row["ci95_low"]) for row in rows])
    high = np.asarray([float(row["ci95_high"]) for row in rows])
    if not np.isfinite(np.concatenate((mean, low, high))).all():
        raise ValueError("figure source contains a nonfinite value")
    if np.any(low > mean) or np.any(mean > high):
        raise ValueError("confidence limits must contain their reported mean")
    if any(int(row["n_seeds"]) != 20 for row in rows):
        raise ValueError("publication figures require all 20 seeds in every estimate")
    return mean, low, high


def _save(fig: plt.Figure, figure_dir: Path, stem: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{stem}.png", dpi=PNG_DPI)
    fig.savefig(
        figure_dir / f"{stem}.pdf",
        metadata={"Creator": "blackjack_rl / " + FIGURE_STYLE_ID, "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def _style_axis(axis: plt.Axes, *, grid_axis: Literal["x", "y"] = "y") -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis=grid_axis, color="#DEDEDE", linewidth=0.55, alpha=0.8)
    axis.tick_params(direction="out", length=3, width=0.7)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=4))


def _legend(fig: plt.Figure, axis: plt.Axes, *, ncol: int) -> None:
    handles, labels = axis.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=ncol,
               bbox_to_anchor=(0.5, 0.005))


def _forest(
    axis: plt.Axes, rows: Sequence[dict[str, str]], *, color: str,
    percent: bool = False,
) -> None:
    mean, low, high = _intervals(rows)
    positions = np.arange(len(AGENTS))
    axis.errorbar(mean, positions, xerr=np.vstack((mean - low, high - mean)),
                  fmt="o", color=color, ecolor=color, capsize=3,
                  elinewidth=1.1, capthick=1.0)
    axis.set_yticks(positions, [AGENT_LABELS[name] for name in AGENTS])
    axis.set_ylim(len(AGENTS) - 0.5, -0.5)
    axis.axvline(0.0, color="#767676", linewidth=0.8)
    _style_axis(axis, grid_axis="x")
    if percent:
        # Student-$t$ limits are displayed as computed, even if outside $[0,1]$.
        axis.set_xlim(min(0.0, float(low.min())), max(1.0, float(high.max())))
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))


@_publication_plot
def plot_capital_gamma(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "capital_gamma_summary.csv"), ("deck", "agent"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharex=True, sharey=True)
    for panel, (axis, deck) in enumerate(zip(axes, DECKS, strict=True)):
        # The points are $\widehat{\varGamma}_{f,d}$, the average of the 20 seed estimates.
        _forest(axis, [index[(deck, agent)] for agent in AGENTS], color=COLORS["C1"])
        axis.set_title(f"({chr(97 + panel)}) {DECK_LABELS[deck]}")
    fig.supxlabel(_math_label("capital_gamma") + " (net payoff per round)", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    _save(fig, figure_dir, "capital_gamma")


@_publication_plot
def plot_condition_performance(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "descriptive_performance.csv"),
                   ("observation_mode", "deck", "agent", "condition"))
    for deck in DECKS:
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.2), sharex=True, sharey=True)
        for panel, (axis, agent) in enumerate(zip(axes.flat, AGENTS, strict=True)):
            for method, style, label in (
                (agent, "-o", "Learned policy"),
                ("basic_strategy_s17", "--s", "Basic strategy"),
            ):
                selected = [index[("hidden", deck, method, name)] for name in CONDITIONS]
                mean, _low, _high = _intervals(selected, "mean_return")
                # $\widehat{J}_{f,d,c,s}$, averaged over $s$.
                # This figure shows means only.
                axis.plot(range(3), mean, style, label=label,
                          color=COLORS["C1"] if method == agent else "#555555")
            axis.axhline(0.0, color="#767676", linewidth=0.8)
            axis.set_title(f"({chr(97 + panel)}) {AGENT_LABELS[agent]}")
            _style_axis(axis)
            axis.set_xticks(range(3), ["C1", "C2", "C3"])
        _legend(fig, axes[0, 0], ncol=2)
        fig.supylabel("Mean net payoff per round", fontsize=9)
        fig.suptitle(DECK_LABELS[deck], fontsize=11)
        fig.tight_layout(rect=(0.04, 0.075, 1, 0.97))
        _save(fig, figure_dir, f"condition_performance_{deck}")


def _curve(
    index: dict[tuple[str, ...], dict[str, str]], axis: plt.Axes,
    *, mode: str, deck: str, agent: str, condition: str, label: str,
    linestyle: str, alpha: float,
) -> None:
    selected = sorted(
        (row for key, row in index.items() if key[:4] == (mode, deck, agent, condition)),
        key=lambda row: int(row["checkpoint_decisions"]),
    )
    planned_decisions = np.arange(10_000, 200_001, 10_000)
    if [int(row["checkpoint_decisions"]) for row in selected] != planned_decisions.tolist():
        raise ValueError(f"incomplete learning curve: {mode}/{deck}/{agent}/{condition}")
    mean, low, high = _intervals(selected, "mean_return")
    color = COLORS[CONDITION_LABELS[condition]]
    axis.plot(planned_decisions, mean, label=label, color=color, linestyle=linestyle)
    axis.fill_between(planned_decisions, low, high, color=color, alpha=alpha, linewidth=0)


def _curve_axes(axes: np.ndarray) -> None:
    for panel, (axis, agent) in enumerate(zip(axes.flat, AGENTS, strict=True)):
        axis.axhline(0.0, color="#767676", linewidth=0.8)
        axis.set_title(f"({chr(97 + panel)}) {AGENT_LABELS[agent]}")
        _style_axis(axis)
        axis.set_xlim(0, 200_000)
        axis.set_xticks([0, 100_000, 200_000])
        axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value / 1000:g}"))


@_publication_plot
def plot_learning_curves(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "learning_curve_summary.csv"),
                   ("observation_mode", "deck", "agent", "condition", "checkpoint_decisions"))
    for deck in DECKS:
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4), sharex=True, sharey=True)
        for axis, agent in zip(axes.flat, AGENTS, strict=True):
            for condition in CONDITIONS:
                label = CONDITION_LABELS[condition]
                _curve(index, axis, mode="hidden", deck=deck, agent=agent,
                       condition=condition, label=label,
                       linestyle=LINESTYLES[label], alpha=0.12)
        _curve_axes(axes)
        _legend(fig, axes[0, 0], ncol=3)
        fig.supxlabel("Training decisions (thousands)", y=0.062, fontsize=9)
        fig.supylabel("Independent evaluation: net payoff per round", fontsize=9)
        fig.suptitle(DECK_LABELS[deck], fontsize=11)
        fig.tight_layout(rect=(0.035, 0.12, 1, 0.97))
        _save(fig, figure_dir, f"learning_curves_{deck}")


@_publication_plot
def plot_running_count_learning_curves(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "learning_curve_summary.csv"),
                   ("observation_mode", "deck", "agent", "condition", "checkpoint_decisions"))
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 5.4), sharex=True, sharey=True)
    for axis, agent in zip(axes.flat, AGENTS, strict=True):
        for condition in (CONDITIONS[0], CONDITIONS[2]):
            for mode, style, mode_label in (
                ("hidden", "-", "base"), ("running_count", "--", "count"),
            ):
                _curve(index, axis, mode=mode, deck="finite_6deck", agent=agent,
                       condition=condition, label=f"{CONDITION_LABELS[condition]}: {mode_label}",
                       linestyle=style, alpha=0.08)
    _curve_axes(axes)
    _legend(fig, axes[0, 0], ncol=4)
    fig.supxlabel("Training decisions (thousands)", y=0.062, fontsize=9)
    fig.supylabel("Independent evaluation: net payoff per round", fontsize=9)
    fig.suptitle("Finite six-deck shoe: base observation and running count", fontsize=11)
    fig.tight_layout(rect=(0.035, 0.12, 1, 0.97))
    _save(fig, figure_dir, "running_count_learning_curves")


@_publication_plot
def plot_count_interaction(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "count_interaction_summary.csv"), ("agent",))
    mean, low, high = _intervals([index[(agent,)] for agent in AGENTS])
    # The points are $\widehat{I}_f$, the average of the 20 seed interaction estimates.
    fig, axis = plt.subplots(figsize=(7.4, 3.8))
    positions = np.arange(len(AGENTS))
    axis.errorbar(positions, mean, yerr=np.vstack((mean - low, high - mean)),
                  fmt="o", color="#9A4D8E", capsize=3, elinewidth=1.1)
    axis.axhline(0.0, color="#767676", linewidth=0.8)
    _style_axis(axis)
    axis.set_xticks(positions, [AGENT_LABELS[name] for name in AGENTS])
    axis.set_ylabel(_math_label("count_interaction") + "\n(net payoff per round)")
    axis.set_title("Running-count interaction in the finite six-deck shoe")
    fig.tight_layout()
    _save(fig, figure_dir, "running_count_interaction")


@_publication_plot
def plot_diagnostics(table_dir: Path, figure_dir: Path) -> None:
    rows = [row for row in _read(table_dir / "diagnostic_seed_summary.csv")
            if row["condition"] == CONDITIONS[2] and row["deck"] == "finite_6deck"]
    index = _index(rows, ("metric", "agent"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    for axis, metric, color in zip(
        axes, ("agreement_rate", "paired_payoff_difference_per_round"),
        (COLORS["C3"], COLORS["C1"]), strict=True,
    ):
        _forest(axis, [index[(metric, agent)] for agent in AGENTS], color=color,
                percent=metric == "agreement_rate")
    axes[0].set_title("(a) Agreement with basic strategy")
    axes[0].set_xlabel("Player decisions (%)")
    axes[1].set_title("(b) Paired payoff differences")
    # $\widehat{D}_c^{\mathrm{round}}$: sum of $D_{c,k}$ per dealt round.
    axes[1].set_xlabel(_math_label("paired_payoff_difference_per_round") + " (net payoff per round)")
    fig.suptitle("C3 in the finite six-deck shoe", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    _save(fig, figure_dir, "decision_diagnostics")


@_publication_plot
def plot_action_use(table_dir: Path, figure_dir: Path) -> None:
    rows = [row for row in _read(table_dir / "action_opportunity_summary.csv")
            if row["statistic"] == "use_given_legal_rate"]
    index = _index(rows, ("deck", "agent", "condition", "action"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.2), sharex=True, sharey=True)
    width = 0.24
    positions = np.arange(len(AGENTS))
    for panel, (axis, deck) in enumerate(zip(axes, DECKS, strict=True)):
        for offset, condition, action, color, hatch, label in (
            (-width, CONDITIONS[1], "double", COLORS["C2"], "", "C2: Double"),
            (0.0, CONDITIONS[2], "double", COLORS["C3"], "//", "C3: Double"),
            (width, CONDITIONS[2], "split", "#9A4D8E", "..", "C3: Split"),
        ):
            mean, low, high = _intervals([index[(deck, agent, condition, action)] for agent in AGENTS])
            # The ratio is chosen_count / legal_opportunity_count within each seed.
            axis.barh(positions + offset, mean, width, label=label, color=color,
                      edgecolor="#333333", linewidth=0.4, hatch=hatch,
                      xerr=np.vstack((mean - low, high - mean)),
                      error_kw={"elinewidth": 0.8, "capsize": 2, "capthick": 0.8})
        axis.set_yticks(positions, [AGENT_LABELS[name] for name in AGENTS])
        axis.set_ylim(len(AGENTS) - 0.6, -0.6)
        axis.set_title(f"({chr(97 + panel)}) {DECK_LABELS[deck]}")
        _style_axis(axis, grid_axis="x")
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    # Set shared limits only after both panels are drawn.
    # Setting them for the first panel disables autoscaling for the second and can clip its intervals.
    _mean, all_low, all_high = _intervals(rows)
    axes[0].set_xlim(min(0.0, float(all_low.min())) - 0.015,
                     max(1.0, float(all_high.max())) + 0.015)
    _legend(fig, axes[0], ncol=3)
    fig.supxlabel("Legal opportunities used (%)", y=0.075, fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    _save(fig, figure_dir, "added_action_use")


@_publication_plot
def plot_opening_benchmark(table_dir: Path, figure_dir: Path) -> None:
    rows = [row for row in _read(table_dir / "opening_first_action_summary.csv")
            if row["statistic"] == "opening_first_action_gap_per_round"]
    index = _index(rows, ("oracle_condition", "agent"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.3), sharex=True, sharey=True)
    for panel, (axis, condition) in enumerate(zip(axes, ("C1", "C2", "C3"), strict=True)):
        _forest(axis, [index[(condition, agent)] for agent in AGENTS], color=COLORS[condition])
        axis.set_title(f"({chr(97 + panel)}) {condition}")
    # $\overline{g}_c$: exact opening gap per dealt round.
    fig.supxlabel(_math_label("opening_first_action_gap_per_round") + " (net payoff per dealt round)", fontsize=9)
    fig.suptitle("Independent card draws", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    _save(fig, figure_dir, "opening_first_action_gap")


def make_all_figures(*, table_dir: Path, figure_dir: Path) -> None:
    for plot in (
        plot_capital_gamma, plot_condition_performance, plot_learning_curves,
        plot_running_count_learning_curves, plot_count_interaction,
        plot_diagnostics, plot_action_use, plot_opening_benchmark,
    ):
        plot(table_dir, figure_dir)


def main(argv: Sequence[str] | None = None) -> None:
    """Regenerate publication figures from existing verified CSV summaries."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--table-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    arguments = parser.parse_args(argv)
    make_all_figures(table_dir=arguments.table_dir, figure_dir=arguments.figure_dir)
    print(f"Saved 10 figures as PDF and PNG in {arguments.figure_dir}")


if __name__ == "__main__":
    main()
