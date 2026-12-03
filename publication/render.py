"""Regenerate the study figures and their accompanying numerical CSVs from archived data."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from blackjack_rl.analysis.plots import (
    AGENT_LABELS,
    DECK_LABELS,
    PUBLICATION_STYLE,
)
from followup.figures import draw, save
from publication.display_data import AGENTS, DECKS, build, rows
from publication.make_conceptual_figure import make_conceptual_figure
from publication.print_figures import draw_primary, plot_long_learning_curves

HERE = Path(__file__).resolve().parent


def points(ax, x, y, low, high, *, label, color, marker):
    ax.errorbar(
        x,
        y,
        xerr=[
            [v - a for v, a in zip(x, low, strict=True)],
            [b - v for v, b in zip(x, high, strict=True)],
        ],
        fmt=marker,
        label=label,
        color=color,
        capsize=2.5,
        markersize=4,
        lw=1,
    )


def comparison_plots(tables, figures):
    pairs = {
        (r["deck"], r["agent"]): r
        for r in rows(tables / "paired_and_direct_summary.csv")
        if r["condition"] == "C3"
    }
    rates = {
        (r["deck"], r["agent"], r["condition"]): r
        for r in rows(tables / "neural_double_rates.csv")
    }
    with plt.rc_context(PUBLICATION_STYLE):
        for is_return in (True, False):
            fig, axes = plt.subplots(
                1,
                2,
                sharex=True,
                sharey=True,
                figsize=(7.4, 3.6),
                layout="none",
            )
            fig.subplots_adjust(
                left=0.145 if is_return else 0.09,
                right=0.985,
                top=0.83,
                bottom=0.228,
                wspace=0.065,
            )
            labels = (
                [AGENT_LABELS[a] for a in AGENTS]
                if is_return
                else [
                    f"{a.upper()}   {c}" for c in ("C2", "C3") for a in ("dqn", "ppo")
                ]
            )
            series = (
                (
                    ("paired", "One decision, then basic strategy"),
                    ("direct", "Complete policies"),
                )
                if is_return
                else (
                    ("train", "During training"),
                    ("final", "Final deterministic policy"),
                )
            )
            for d, ax in zip(DECKS, axes, strict=True):
                z = (
                    [pairs[d, a] for a in AGENTS]
                    if is_return
                    else [rates[d, a, c] for c in ("C2", "C3") for a in ("dqn", "ppo")]
                )
                ax.axvline(0, lw=0.7, color="0.55")
                for i, ((prefix, lab), col, mark) in enumerate(
                    zip(series, ("#276597", "#a5472b"), ("o", "s"), strict=True)
                ):
                    scale = 1 if is_return else 100
                    vals = [
                        [float(r[prefix + "_" + field]) * scale for r in z]
                        for field in ("mean", "ci95_low", "ci95_high")
                    ]
                    points(
                        ax,
                        vals[0],
                        [j + (i - 0.5) * 0.28 for j in range(len(z))],
                        vals[1],
                        vals[2],
                        label=lab,
                        color=col,
                        marker=mark,
                    )
                ax.set_title(DECK_LABELS[d])
                ax.set_yticks(range(len(labels)), labels)
                ax.grid(axis="x", color="0.92", lw=0.5)
                ax.set_axisbelow(True)
            axes[0].invert_yaxis()
            fig.suptitle(
                "C3: basic strategy minus learner"
                if is_return
                else "Use of Double when it was legal",
                fontsize=10,
                y=0.99,
            )
            xlabel = fig.supxlabel(
                "Difference in net payoff per dealt round"
                if is_return
                else "Legal Double opportunities used (%)",
                fontsize=9,
                y=0.105,
            )
            legend = fig.legend(
                *axes[0].get_legend_handles_labels(),
                loc="lower center",
                bbox_to_anchor=(0.5, 0),
                ncols=2,
                fontsize=8,
                frameon=False,
            )
            # Keep the axis units visibly separate from the explanation of the markers.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            if (
                legend.get_window_extent(renderer).y1 + 2
                >= xlabel.get_window_extent(renderer).y0
            ):
                raise ValueError("The horizontal axis label overlaps the legend.")
            save(
                fig,
                figures,
                "paired_and_direct_returns"
                if is_return
                else "double_training_and_evaluation",
            )


def build_figures(primary, secondary, tables, figures):
    figures.mkdir(parents=True, exist_ok=True)
    draw_primary(primary, figures)
    # Stage the two input tables beside the figures in a temporary directory.
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        for stem in ("long_curve_summary", "paired_and_direct_returns"):
            shutil.copyfile(secondary / (stem + ".csv"), directory / (stem + ".csv"))
        summary = list(rows(secondary / "seed_summary.csv"))
        for r in summary:
            for field in ("mean", "ci95_low", "ci95_high"):
                r[field] = float(r[field])
        draw(summary, directory)
        for stem in ("budget_effect", "observation_controls"):
            for ext in (".pdf", ".png"):
                shutil.copyfile(directory / (stem + ext), figures / (stem + ext))
    plot_long_learning_curves(secondary, figures)
    comparison_plots(tables, figures)
    make_conceptual_figure(figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--primary",
        type=Path,
        default=HERE / "data" / "primary",
        help="Primary analysis table directory.",
    )
    parser.add_argument(
        "--followup",
        type=Path,
        default=HERE / "data" / "followup",
        help="Follow-up analysis table directory.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for the two output folders: tables and figures.",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output directory")
    args.output.mkdir(parents=True)
    build(args.followup, args.output / "tables")
    build_figures(
        args.primary, args.followup, args.output / "tables", args.output / "figures"
    )
    print(f"Wrote ten display CSVs and sixteen PDF/PNG figure pairs to {args.output}.")


if __name__ == "__main__":
    main()
