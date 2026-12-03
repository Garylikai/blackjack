"""Draw the primary figures and long-budget curves at their printed dimensions."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from blackjack_rl.analysis.plots import (
    AGENT_LABELS,
    AGENTS,
    COLORS,
    CONDITION_LABELS,
    CONDITIONS,
    DECK_LABELS,
    DECKS,
    LINESTYLES,
    PNG_DPI,
    _curve,
    _curve_axes,
    _forest,
    _index,
    _intervals,
    _math_label,
    _publication_plot,
    _read,
    _style_axis,
)
from followup.figures import save as save_cropped


def _save(fig: plt.Figure, figure_dir: Path, stem: str) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / f"{stem}.png", dpi=PNG_DPI)
    fig.savefig(
        figure_dir / f"{stem}.pdf",
        metadata={
            "Creator": "blackjack_rl / publication print layout",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)


def _panel_layout(
    fig: plt.Figure,
    *,
    title: str = "",
    xlabel: str = "",
    ylabel: str = "",
    legend_columns: int = 0,
) -> None:
    """Reserve each margin once, using physical distances in points."""
    width, height = fig.get_size_inches() * 72
    edge = 4.5
    title_gap = 18.0
    x_gap = 8.0
    y_gap = 3.5
    legend_gap = 9.0
    title_artist = (
        fig.suptitle(title, fontsize=11, y=1 - edge / height) if title else None
    )
    x_artist = fig.supxlabel(xlabel, fontsize=9) if xlabel else None
    y_artist = fig.supylabel(ylabel, fontsize=9, x=edge / width) if ylabel else None
    legend = None
    if legend_columns:
        handles, labels = fig.axes[0].get_legend_handles_labels()
        legend = fig.legend(
            handles,
            labels,
            loc="lower center",
            ncols=legend_columns,
            bbox_to_anchor=(0.5, edge / height),
            borderaxespad=0,
            borderpad=0,
        )
    # All four shared artists get explicit space below. Including them in
    # tight_layout as well would add a second margin around the panel grid.
    for artist in (title_artist, x_artist, y_artist, legend):
        if artist is not None:
            artist.set_in_layout(False)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points_per_pixel = 72 / fig.dpi

    def size(artist, dimension):
        if artist is None:
            return 0.0
        box = artist.get_window_extent(renderer)
        return getattr(box, dimension) * points_per_pixel

    top = size(title_artist, "height") + title_gap if title_artist is not None else 0
    left = size(y_artist, "width") + y_gap if y_artist is not None else 0
    below_label = size(legend, "height") + legend_gap if legend is not None else 0
    bottom = below_label + (
        size(x_artist, "height") + x_gap if x_artist is not None else 0
    )
    fig.tight_layout(
        pad=0.5,
        w_pad=1.15,
        h_pad=0.85,
        rect=(left / width, bottom / height, 1, 1 - top / height),
    )
    boxes = [ax.get_position() for ax in fig.axes]
    x_center = (min(b.x0 for b in boxes) + max(b.x1 for b in boxes)) / 2
    y_center = (min(b.y0 for b in boxes) + max(b.y1 for b in boxes)) / 2
    if x_artist is not None:
        x_artist.set_position((x_center, (edge + below_label) / height))
    if y_artist is not None:
        y_artist.set_y(y_center)
    if legend is not None:
        legend.set_bbox_to_anchor((x_center, edge / height))


@_publication_plot
def plot_capital_gamma(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "capital_gamma_summary.csv"), ("deck", "agent"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.85), sharex=True, sharey=True)
    for panel, (axis, deck) in enumerate(zip(axes, DECKS, strict=True)):
        # The points are $\widehat{\varGamma}_{f,d}$, the average of the 20 seed estimates.
        _forest(axis, [index[(deck, agent)] for agent in AGENTS], color=COLORS["C1"])
        axis.set_title(f"({chr(97 + panel)}) {DECK_LABELS[deck]}")
    _panel_layout(fig, xlabel=_math_label("capital_gamma") + " (net payoff per round)")
    _save(fig, figure_dir, "capital_gamma")


@_publication_plot
def plot_condition_performance(table_dir: Path, figure_dir: Path) -> None:
    index = _index(
        _read(table_dir / "descriptive_performance.csv"),
        ("observation_mode", "deck", "agent", "condition"),
    )
    for deck in DECKS:
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.65), sharex=True, sharey=True)
        for panel, (axis, agent) in enumerate(zip(axes.flat, AGENTS, strict=True)):
            for method, style, label in (
                (agent, "-o", "Learned policy"),
                ("basic_strategy_s17", "--s", "Basic strategy"),
            ):
                selected = [
                    index[("hidden", deck, method, name)] for name in CONDITIONS
                ]
                mean, _low, _high = _intervals(selected, "mean_return")
                # $\widehat{J}_{f,d,c,s}$, averaged over $s$.
                # This figure shows means only.
                axis.plot(
                    range(3),
                    mean,
                    style,
                    label=label,
                    color=COLORS["C1"] if method == agent else "#555555",
                )
            axis.axhline(0.0, color="#767676", linewidth=0.8)
            axis.set_title(f"({chr(97 + panel)}) {AGENT_LABELS[agent]}")
            _style_axis(axis)
            axis.set_xticks(range(3), ["C1", "C2", "C3"])
        _panel_layout(
            fig,
            title=DECK_LABELS[deck],
            ylabel="Mean net payoff per round",
            legend_columns=2,
        )
        _save(fig, figure_dir, f"condition_performance_{deck}")


@_publication_plot
def plot_learning_curves(table_dir: Path, figure_dir: Path) -> None:
    index = _index(
        _read(table_dir / "learning_curve_summary.csv"),
        ("observation_mode", "deck", "agent", "condition", "checkpoint_decisions"),
    )
    for deck in DECKS:
        fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.70), sharex=True, sharey=True)
        for axis, agent in zip(axes.flat, AGENTS, strict=True):
            for condition in CONDITIONS:
                label = CONDITION_LABELS[condition]
                _curve(
                    index,
                    axis,
                    mode="hidden",
                    deck=deck,
                    agent=agent,
                    condition=condition,
                    label=label,
                    linestyle=LINESTYLES[label],
                    alpha=0.12,
                )
        _curve_axes(axes)
        _panel_layout(
            fig,
            title=DECK_LABELS[deck],
            xlabel="Training decisions (thousands)",
            ylabel="Independent evaluation: net payoff per round",
            legend_columns=3,
        )
        _save(fig, figure_dir, f"learning_curves_{deck}")


@_publication_plot
def plot_running_count_learning_curves(table_dir: Path, figure_dir: Path) -> None:
    index = _index(
        _read(table_dir / "learning_curve_summary.csv"),
        ("observation_mode", "deck", "agent", "condition", "checkpoint_decisions"),
    )
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 3.70), sharex=True, sharey=True)
    for axis, agent in zip(axes.flat, AGENTS, strict=True):
        for condition in (CONDITIONS[0], CONDITIONS[2]):
            for mode, style, mode_label in (
                ("hidden", "-", "base"),
                ("running_count", "--", "count"),
            ):
                _curve(
                    index,
                    axis,
                    mode=mode,
                    deck="finite_6deck",
                    agent=agent,
                    condition=condition,
                    label=f"{CONDITION_LABELS[condition]}: {mode_label}",
                    linestyle=style,
                    alpha=0.08,
                )
    _curve_axes(axes)
    _panel_layout(
        fig,
        title="Finite six-deck shoe: base observation and running count",
        xlabel="Training decisions (thousands)",
        ylabel="Independent evaluation: net payoff per round",
        legend_columns=4,
    )
    _save(fig, figure_dir, "running_count_learning_curves")


@_publication_plot
def plot_count_interaction(table_dir: Path, figure_dir: Path) -> None:
    index = _index(_read(table_dir / "count_interaction_summary.csv"), ("agent",))
    mean, low, high = _intervals([index[(agent,)] for agent in AGENTS])
    # The points are $\widehat{I}_f$, the average of the 20 seed interaction estimates.
    fig, axis = plt.subplots(figsize=(5.5, 2.75))
    positions = np.arange(len(AGENTS))
    axis.errorbar(
        positions,
        mean,
        yerr=np.vstack((mean - low, high - mean)),
        fmt="o",
        color="#9A4D8E",
        capsize=3,
        elinewidth=1.1,
    )
    axis.axhline(0.0, color="#767676", linewidth=0.8)
    _style_axis(axis)
    axis.set_xticks(positions, [AGENT_LABELS[name] for name in AGENTS])
    axis.set_ylabel(_math_label("count_interaction") + "\n(net payoff per round)")
    axis.set_title("Running-count interaction in the finite six-deck shoe")
    fig.tight_layout(pad=0.55)
    _save(fig, figure_dir, "running_count_interaction")


@_publication_plot
def plot_diagnostics(table_dir: Path, figure_dir: Path) -> None:
    rows = [
        row
        for row in _read(table_dir / "diagnostic_seed_summary.csv")
        if row["condition"] == CONDITIONS[2] and row["deck"] == "finite_6deck"
    ]
    index = _index(rows, ("metric", "agent"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), sharey=True)
    for axis, metric, color in zip(
        axes,
        ("agreement_rate", "paired_payoff_difference_per_round"),
        (COLORS["C3"], COLORS["C1"]),
        strict=True,
    ):
        _forest(
            axis,
            [index[(metric, agent)] for agent in AGENTS],
            color=color,
            percent=metric == "agreement_rate",
        )
    axes[0].set_title("(a) Agreement with basic strategy")
    axes[0].set_xlabel("Player decisions (%)")
    axes[1].set_title("(b) Paired payoff differences")
    # $\widehat{D}_c^{\mathrm{round}}$: sum of $D_{c,k}$ per dealt round.
    axes[1].set_xlabel(
        _math_label("paired_payoff_difference_per_round") + " (net payoff per round)"
    )
    _panel_layout(fig, title="C3 in the finite six-deck shoe")
    _save(fig, figure_dir, "decision_diagnostics")


@_publication_plot
def plot_action_use(table_dir: Path, figure_dir: Path) -> None:
    rows = [
        row
        for row in _read(table_dir / "action_opportunity_summary.csv")
        if row["statistic"] == "use_given_legal_rate"
    ]
    index = _index(rows, ("deck", "agent", "condition", "action"))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.75), sharex=True, sharey=True)
    width = 0.24
    positions = np.arange(len(AGENTS))
    for panel, (axis, deck) in enumerate(zip(axes, DECKS, strict=True)):
        for offset, condition, action, color, hatch, label in (
            (-width, CONDITIONS[1], "double", COLORS["C2"], "", "C2: Double"),
            (0.0, CONDITIONS[2], "double", COLORS["C3"], "//", "C3: Double"),
            (width, CONDITIONS[2], "split", "#9A4D8E", "..", "C3: Split"),
        ):
            mean, low, high = _intervals(
                [index[(deck, agent, condition, action)] for agent in AGENTS]
            )
            # The ratio is chosen_count / legal_opportunity_count within each seed.
            axis.barh(
                positions + offset,
                mean,
                width,
                label=label,
                color=color,
                edgecolor="#333333",
                linewidth=0.4,
                hatch=hatch,
                xerr=np.vstack((mean - low, high - mean)),
                error_kw={"elinewidth": 0.8, "capsize": 2, "capthick": 0.8},
            )
        axis.set_yticks(positions, [AGENT_LABELS[name] for name in AGENTS])
        axis.set_ylim(len(AGENTS) - 0.6, -0.6)
        axis.set_title(f"({chr(97 + panel)}) {DECK_LABELS[deck]}")
        _style_axis(axis, grid_axis="x")
        axis.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    # Set shared limits only after both panels are drawn.
    # Setting them for the first panel disables autoscaling for the second and can clip its intervals.
    _mean, all_low, all_high = _intervals(rows)
    axes[0].set_xlim(
        min(0.0, float(all_low.min())) - 0.015, max(1.0, float(all_high.max())) + 0.015
    )
    _panel_layout(fig, xlabel="Legal opportunities used (%)", legend_columns=3)
    _save(fig, figure_dir, "added_action_use")


@_publication_plot
def plot_opening_benchmark(table_dir: Path, figure_dir: Path) -> None:
    rows = [
        row
        for row in _read(table_dir / "opening_first_action_summary.csv")
        if row["statistic"] == "opening_first_action_gap_per_round"
    ]
    index = _index(rows, ("oracle_condition", "agent"))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.00), sharex=True, sharey=True)
    for panel, (axis, condition) in enumerate(
        zip(axes, ("C1", "C2", "C3"), strict=True)
    ):
        _forest(
            axis,
            [index[(condition, agent)] for agent in AGENTS],
            color=COLORS[condition],
        )
        axis.set_title(f"({chr(97 + panel)}) {condition}")
    # $\overline{g}_c$: exact opening gap per dealt round.
    _panel_layout(
        fig,
        title="Independent card draws",
        xlabel=_math_label("opening_first_action_gap_per_round")
        + " (net payoff per dealt round)",
    )
    _save(fig, figure_dir, "opening_first_action_gap")


@_publication_plot
def plot_long_learning_curves(table_dir: Path, figure_dir: Path) -> None:
    """Plot the five archived long-budget checkpoints for C1 and C3."""
    curves = _read(table_dir / "long_curve_summary.csv")
    fig, axes = plt.subplots(
        2, 3, sharex=True, sharey=True, figsize=(7.4, 3.60), layout="constrained"
    )
    for row, deck in enumerate(DECKS):
        for column, agent in enumerate(("mc", "dqn", "ppo")):
            axis = axes[row, column]
            for condition in ("C1", "C3"):
                values = sorted(
                    (
                        record
                        for record in curves
                        if record["agent"] == agent
                        and record["deck"] == deck
                        and record["condition"] == condition
                    ),
                    key=lambda record: int(record["checkpoint_decisions"]),
                )
                budgets = [int(record["checkpoint_decisions"]) for record in values]
                if budgets != [200_000, 400_000, 600_000, 800_000, 1_000_000]:
                    raise ValueError(
                        f"incomplete long learning curve: {deck}/{agent}/{condition}"
                    )
                millions = np.asarray(budgets) / 1_000_000
                mean, low, high = _intervals(values)
                axis.plot(
                    millions, mean, marker="o", label=condition, color=COLORS[condition]
                )
                axis.fill_between(
                    millions, low, high, color=COLORS[condition], alpha=0.14
                )
            if row == 0:
                axis.set_title(AGENT_LABELS[agent])
            if column == 0:
                axis.set_ylabel(DECK_LABELS[deck] + "\nNet return per round")
            axis.set_xticks([0.2, 0.6, 1.0])
    axes[0, 0].legend()
    fig.supxlabel("Training decisions (millions)")
    save_cropped(fig, figure_dir, "long_learning_curves")


def draw_primary(table_dir: Path, figure_dir: Path) -> None:
    """Render the ten displays based on the primary experiment."""
    for draw in (
        plot_capital_gamma,
        plot_condition_performance,
        plot_learning_curves,
        plot_running_count_learning_curves,
        plot_count_interaction,
        plot_diagnostics,
        plot_action_use,
        plot_opening_benchmark,
    ):
        draw(table_dir, figure_dir)
