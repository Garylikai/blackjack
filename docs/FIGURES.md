# Publication figures

The [publication renderer](../publication/README.md) produces all 16 figures at the dimensions used in the article and supplement. The [display source map](../publication/DISPLAY_SOURCES.md) links each figure to its numerical sources. The commands below reproduce the ten figures in the frozen primary analysis.


`blackjack-analyze --run-dir study_runs/formal` produces all ten figures from the verified seed summaries. The plotting code is `src/blackjack_rl/analysis/plots.py`. There is no manual transcription of data, new experiment, or plotting dependency beyond pinned Matplotlib.

To redraw figures from existing verified summaries without training policies or recalculating statistical tests, use:

```bash
blackjack-figures --table-dir study_runs/formal/analysis/tables --figure-dir study_runs/publication_figures
```

This command checks plotting inputs and writes figures to the chosen destination. The separate destination preserves the original analysis files and their recorded checksums. It does not repeat the full analysis provenance checks or replace an analysis manifest. New full-study analyses call the same plotting functions automatically and record the resulting checksums.

The completed primary figures are included in [results/figures/](../results/figures/). To redraw them, use `blackjack-figures --table-dir results/tables --figure-dir study_runs/redrawn_figures`. The [results guide](../results/README.md) links every PDF, PNG, and input table.

## Style and scientific meaning

The frozen primary figures use 7.4-inch-wide canvases. DejaVu Sans is bundled with Matplotlib, with its bundled STIX mathematical italic glyphs for the variant Greek capitals. Rendering does not require a system font or a LaTeX installation. Each figure is saved as a vector PDF with embedded TrueType fonts and a 600-dpi PNG on a white background. The canvas dimensions are fixed instead of being changed by tight cropping. The [publication figures](../publication/figures/) provide the PDFs used in the manuscript and supplement.

Blue, red, and green consistently identify C1, C2, and C3 in the learning curves and opening panels. Final-return comparisons use blue for the learner and gray for basic strategy, with an explicit legend. Line styles distinguish the three conditions in grayscale. Count comparisons use solid lines for base observations and dashed lines for count observations; color identifies C1 or C3. Action-use bars add hatch patterns. Legends sit outside dense panels. Descriptive comparisons label the learner and basic strategy explicitly.

Comparable panels within a figure share numerical scales. Bar plots retain zero as the bar baseline. All confidence limits are displayed unchanged, including a Student-$t$ rate interval extending outside zero to one. The code does not clip an interval, smooth a curve, change a statistic, insert significance stars, or substitute decision-level uncertainty for seed-level uncertainty. Learning-curve x coordinates are the planned decision counts; the actual checkpoint counts and overshoots remain in the exported records.

The primary comparison uses horizontal points and intervals to make method names readable. The running-count interaction retains its vertical quantity axis, as specified in the manuscript. The diagnostic plot labels both its agreement denominator and its paired-payoff units. Return axes express net payoff in units of the initial wager. Action-use and agreement axes identify their respective proportions, and diagnostic axes state the payoff denominator.

## Mathematical labels

The source formulas in `MANUSCRIPT_MATH_LABELS` use the manuscript's exact commands, including $\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$ and $\widehat{I}=\widehat{\varDelta}_L^{\mathrm{count}}-\widehat{\varDelta}_L^{\mathrm{base}}$. In the manuscript, `amsmath` defines the variant capitals as italic Greek letters. Matplotlib's mathtext does not recognize `\varGamma` or `\varDelta`, and `\mathit{\Gamma}` and `\mathit{\Delta}` still render upright capitals. The small `_math_label` renderer therefore maps these two commands to the corresponding Unicode mathematical italic glyphs, U+1D6E4 and U+1D6E5, using fonts bundled with Matplotlib. This preserves the italic variants and requires no external LaTeX installation. Other symbols, accents, subscripts and superscripts retain their canonical formulas. The text font is DejaVu Sans. Mathematical symbols use the manuscript's italic variants.

Tests check the actual parsed glyphs and the formulas used on all four mathematical axes. Plotting style `publication` controls appearance and notation without changing the data, primary sign, count interaction, or intervals.

## Figure sources

| Figure stem | CSV source | Plotted quantity |
|:---|:---|:---|
| `capital_gamma` | `capital_gamma_summary.csv` | $\widehat{\varGamma}_{f,d}$, the average of seed-level estimates, and a 95% Student-$t$ interval |
| `condition_performance_infinite`, `condition_performance_finite_6deck` | `descriptive_performance.csv` | Mean final net return, averaged across seeds; means only, matching the manuscript caption |
| `learning_curves_infinite`, `learning_curves_finite_6deck` | `learning_curve_summary.csv` | Independent evaluation mean and 95% Student-$t$ interval at each checkpoint |
| `running_count_learning_curves` | `learning_curve_summary.csv` | The same checkpoint measure for C1/C3 with base/count observations |
| `running_count_interaction` | `count_interaction_summary.csv` | $\widehat{I}_f$, the average of seed-level interaction estimates, and a 95% Student-$t$ interval |
| `decision_diagnostics` | `diagnostic_seed_summary.csv` | C3 finite-shoe agreement and $\widehat{D}_c^{\mathrm{round}}$, with seed-level intervals |
| `added_action_use` | `action_opportunity_summary.csv` | Mean across the 20 seed-specific chosen/legal ratios, with a marginal interval across seeds |
| `opening_first_action_gap` | `opening_first_action_summary.csv` | Mean $\overline{g}_c$ and seed-level interval for the exact first-action benchmark |

The primary plotter checks that each summary row it uses reports `n_seeds=20`. The analysis that creates the rows verifies the underlying seed coverage. Missing curves, duplicated keys, nonfinite numbers and invalid confidence bounds stop plotting. The analysis manifest records `figure_style_id`, PNG resolution, source hashes, software versions, and output checksums. Styling is applied with a local Matplotlib context and is restored after each plot. PDF output omits creation and modification dates, so rerendering on the same software and font setup does not change a figure just because the clock has advanced.

## Design inspiration

The general typography, restrained axes, semantic colors and external-legend ideas were informed by [figures4papers](https://github.com/ChenLiu-1996/figures4papers), particularly its [design guide](https://github.com/ChenLiu-1996/figures4papers/blob/main/scientific-figure-making/references/design-theory.md) and [API guide](https://github.com/ChenLiu-1996/figures4papers/blob/main/scientific-figure-making/references/api.md). This project independently implements those general plotting techniques in Matplotlib. It does not bundle upstream source or assets.

The artificial tables in `tests/test_publication_figures.py` exist only to test rendering, numerical encodings and validation failures. Any separate preview made from those tables must say that it contains demonstration data. They are not study estimates and must not be inserted into the article's results.
