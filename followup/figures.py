"""Publication figures from seed summaries, with the same labels and units as the primary study."""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from blackjack_rl.analysis.plots import AGENT_LABELS, DECK_LABELS, PUBLICATION_STYLE


def save(fig, dest, stem):
    fig.savefig(
        dest / (stem + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(dest / (stem + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def dot(ax, x, row, color, label=None):
    mean = row["mean"]
    ax.errorbar(
        x,
        mean,
        yerr=[[max(0, mean - row["ci95_low"])], [max(0, row["ci95_high"] - mean)]],
        fmt="o",
        color=color,
        capsize=3,
        label=label,
    )


def draw(summary, dest):
    from .analysis import average_ci

    idx = {
        (r["arm"], r["agent"], r["deck"], r["condition"], r["metric"]): r
        for r in summary
    }
    with plt.rc_context(PUBLICATION_STYLE):
        fig, axs = plt.subplots(
            1, 2, figsize=(7.2, 3.2), layout="constrained", sharey=True
        )
        for ax, deck in zip(axs, DECK_LABELS, strict=True):
            for x, a in enumerate(("mc", "dqn", "ppo")):
                dot(
                    ax,
                    x,
                    idx[
                        "long",
                        a,
                        deck,
                        "C3_minus_C1",
                        "change_in_learner_gain_vs_primary",
                    ],
                    "#276597",
                )
            ax.set_xticks(range(3), ["First-visit MC", "DQN", "PPO"])
            ax.axhline(0, color="0.45", lw=0.8)
            ax.set_title(DECK_LABELS[deck])
        axs[0].set_ylabel(
            "Change in gain from C1 to C3\n(1,000,000 minus 200,000 decisions)"
        )
        save(fig, dest, "budget_effect")
        fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained")
        for x, a in enumerate(("mc", "sarsa")):
            dot(
                axs[0],
                x,
                idx["split_context", a, "infinite", "C3", "return_minus_primary"],
                "#276597",
            )
        axs[0].set_xticks([0, 1], ["First-visit MC", "SARSA"])
        axs[0].set_title("Public split-hand information")
        axs[0].set_ylabel("Change in net return per dealt round")
        for x, c in enumerate(("C1", "C3")):
            for offset, (metric, label, col) in enumerate(
                [
                    ("return_minus_primary", "Unrelated minus base", "#276597"),
                    (
                        "return_minus_real_count",
                        "Unrelated minus real count",
                        "#ab4b31",
                    ),
                ]
            ):
                dot(
                    axs[1],
                    x + (offset - 0.5) * 0.20,
                    idx["unrelated_count", "mc", "finite_6deck", c, metric],
                    col,
                    label if x == 0 else None,
                )
        axs[1].set_xticks([0, 1], ["C1", "C3"])
        axs[1].set_title("Five-level count control")
        axs[1].legend(fontsize=7, loc="best")
        for ax in axs:
            ax.axhline(0, color="0.45", lw=0.8)
        save(fig, dest, "observation_controls")
        with (dest / "paired_and_direct_returns.csv").open() as h:
            data = list(csv.DictReader(h))
        fig, axs = plt.subplots(
            1, 2, figsize=(7.4, 3.3), sharey=True, layout="constrained"
        )
        for ax, deck in zip(axs, DECK_LABELS, strict=True):
            for i, a in enumerate(
                ("mc", "off_policy_mc", "sarsa", "q_learning", "dqn", "ppo")
            ):
                block = [
                    r
                    for r in data
                    if r["condition"] == "C3" and r["agent"] == a and r["deck"] == deck
                ]
                for j, (field, label, col) in enumerate(
                    [
                        ("paired_current_round", "Paired, current round", "#276597"),
                        (
                            "direct_basic_minus_learner",
                            "Full policy difference",
                            "#ab4b31",
                        ),
                    ]
                ):
                    v = average_ci([float(r[field]) for r in block])
                    ax.errorbar(
                        v["mean"],
                        i + (j - 0.5) * 0.28,
                        xerr=[
                            [v["mean"] - v["ci95_low"]],
                            [v["ci95_high"] - v["mean"]],
                        ],
                        fmt="o",
                        color=col,
                        capsize=2,
                        label=label if i == 0 else None,
                    )
            ax.set_title(DECK_LABELS[deck])
            ax.set_xlabel("Net payoff per dealt round")
            ax.axvline(0, color="0.45", lw=0.8)
        axs[0].set_yticks(
            np.arange(6),
            [
                AGENT_LABELS[a]
                for a in ("mc", "off_policy_mc", "sarsa", "q_learning", "dqn", "ppo")
            ],
        )
        axs[0].invert_yaxis()
        axs[1].legend(fontsize=7)
        save(fig, dest, "paired_and_direct_returns")

        with (dest / "long_curve_summary.csv").open() as h:
            curves = list(csv.DictReader(h))
        fig, axes = plt.subplots(
            2, 3, sharex=True, sharey=True, figsize=(7.4, 4.7), layout="constrained"
        )
        for i, deck in enumerate(DECK_LABELS):
            for j, agent in enumerate(("mc", "dqn", "ppo")):
                ax = axes[i, j]
                for cond, col in (("C1", "#3775BA"), ("C3", "#27835D")):
                    vals = sorted(
                        (
                            r
                            for r in curves
                            if (r["agent"], r["deck"], r["condition"])
                            == (agent, deck, cond)
                        ),
                        key=lambda r: int(r["checkpoint_decisions"]),
                    )
                    budget_millions = np.array(
                        [int(r["checkpoint_decisions"]) / 1_000_000 for r in vals]
                    )
                    ax.plot(
                        budget_millions,
                        [float(r["mean"]) for r in vals],
                        marker="o",
                        label=cond,
                        color=col,
                    )
                    ax.fill_between(
                        budget_millions,
                        [float(r["ci95_low"]) for r in vals],
                        [float(r["ci95_high"]) for r in vals],
                        color=col,
                        alpha=0.14,
                    )
                if i == 0:
                    ax.set_title(AGENT_LABELS[agent])
                if j == 0:
                    ax.set_ylabel(DECK_LABELS[deck] + "\nNet return per round")
                ax.set_xticks([0.2, 0.6, 1.0])
        axes[0, 0].legend()
        fig.supxlabel("Training decisions (millions)")
        save(fig, dest, "long_learning_curves")
