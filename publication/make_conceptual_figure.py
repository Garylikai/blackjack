#!/usr/bin/env python3
"""Draw the conceptual figure for the Discussion, without simulation data."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def make_conceptual_figure(figure_dir: Path) -> None:
    """Save the application diagram as a vector PDF and a 600-dpi PNG."""
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": None,
        "text.usetex": False,
    }
    with plt.rc_context(style):
        # Match the 7.4-inch source width of the other full-width figures.
        # Keep this canvas size when exporting so LaTeX scales fonts uniformly.
        width, height = 7.4, 4.25
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, width), ylim=(0, height))
        ax.set_axis_off()
        ink = "#1C2A3A"
        muted = "#485767"
        text_regions = []

        def text(
            x,
            y,
            content,
            *,
            size=9,
            weight="normal",
            color=ink,
            align="left",
            region=None,
        ):
            item = ax.text(
                x,
                y,
                content,
                fontsize=size,
                fontweight=weight,
                color=color,
                ha=align,
                va="top",
                linespacing=1.4,
            )
            if region is None:
                region = (0, 0, width, height)
            text_regions.append((item, region))
            return item

        def card(x, y, width, height, *, fill, edge):
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    width,
                    height,
                    boxstyle="round,pad=0.0,rounding_size=0.055",
                    linewidth=0.8,
                    edgecolor=edge,
                    facecolor=fill,
                )
            )
            return (x + 0.08, y + 0.08, x + width - 0.08, y + height - 0.08)

        text(
            0.14,
            4.12,
            "(a)  Additional actions and learned performance",
            size=10,
            weight="bold",
        )

        left = card(0.14, 2.83, 3.46, 1.00, fill="#EFF7F2", edge="#88B59B")
        text(
            0.29,
            3.68,
            "What remains possible",
            size=9.5,
            weight="bold",
            color="#216744",
            region=left,
        )
        text(
            0.29,
            3.38,
            "Existing choices remain available.\n"
            "Under otherwise unchanged conditions,\n"
            "optimal expected return cannot decrease.",
            size=9,
            region=left,
        )

        right = card(3.80, 2.83, 3.46, 1.00, fill="#EFF5FC", edge="#8CAED0")
        text(
            3.95,
            3.68,
            "What must be learned",
            size=9.5,
            weight="bold",
            color="#245E93",
            region=right,
        )
        text(
            3.95,
            3.38,
            "Learning must identify when added\n"
            "actions are useful. Available information\n"
            "and training experience may limit gains.",
            size=9,
            region=right,
        )

        finding = card(0.14, 2.02, 7.12, 0.70, fill="#F4F5F7", edge="#BCC4CC")
        text(
            3.70,
            2.61,
            "Observed gain from adding Double and Split",
            size=9,
            weight="bold",
            align="center",
            region=finding,
        )
        text(
            3.70,
            2.42,
            "Basic strategy had larger mean gains than each of the six learners.",
            size=9,
            align="center",
            region=finding,
        )
        text(
            3.70,
            2.23,
            "20 seeds · two dealing models · 200,000 training decisions per run",
            size=8,
            color=muted,
            align="center",
            region=finding,
        )

        text(
            0.14,
            1.83,
            "(b)  Possible settings for future studies",
            size=10,
            weight="bold",
        )
        examples = [
            (
                0.14,
                "Flood response",
                "#EFF6FB",
                "#8EAFCB",
                "#245E93",
                "Add pumping capacity\nat one site.",
                "Coordinate deployment\nacross threatened sites.",
            ),
            (
                2.58,
                "Power systems",
                "#FCF7EC",
                "#C7B079",
                "#796020",
                "Activate additional\nreserve capacity.",
                "Coordinate dispatch\nacross facilities.",
            ),
            (
                5.02,
                "Supply chains",
                "#F4F1FA",
                "#AEA0C9",
                "#645285",
                "Expedite replenishment\nat one warehouse.",
                "Coordinate deliveries\nacross warehouses.",
            ),
        ]
        for x, title, fill, edge, accent, first, second in examples:
            region = card(x, 0.14, 2.24, 1.38, fill=fill, edge=edge)
            text(
                x + 0.14,
                1.39,
                title,
                size=9.5,
                weight="bold",
                color=accent,
                region=region,
            )
            ax.plot([x + 0.14, x + 2.10], [1.16, 1.16], color=edge, linewidth=0.7)
            text(x + 0.14, 1.03, first, size=9, region=region)
            text(x + 0.14, 0.61, second, size=9, region=region)

        # Check text placement at the intended publication dimensions.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        for item, region in text_regions:
            bounds = item.get_window_extent(renderer)
            low = ax.transData.transform(region[:2])
            high = ax.transData.transform(region[2:])
            if (
                bounds.x0 < low[0]
                or bounds.y0 < low[1]
                or bounds.x1 > high[0]
                or bounds.y1 > high[1]
            ):
                raise RuntimeError(f"Text does not fit its panel: {item.get_text()}")

        figure_dir.mkdir(parents=True, exist_ok=True)
        stem = figure_dir / "broader_implications"
        # Do not crop with bbox_inches="tight": it would change the PDF width.
        fig.savefig(
            stem.with_suffix(".pdf"),
            metadata={
                "Title": "Additional actions, learned performance, and possible applications",
                "Creator": "Blackjack manuscript conceptual figure",
                "CreationDate": None,
                "ModDate": None,
            },
        )
        fig.savefig(stem.with_suffix(".png"), dpi=600)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "figures",
    )
    arguments = parser.parse_args()
    make_conceptual_figure(arguments.figure_dir)
    print(f"Saved the application diagram as PDF and PNG in {arguments.figure_dir}")


if __name__ == "__main__":
    main()
