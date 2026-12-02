# Statistical analysis

The follow-up experiments pair the same 20 seeds and report descriptive marginal intervals for budget effects, observation controls and parameter changes. For each inferential test in the primary experiment, Holm adjustment is applied separately to the 12 primary contrasts and the six running-count interactions. Use [the secondary workflow](../followup/README.md) for definitions and [the display map](../publication/DISPLAY_SOURCES.md) for the underlying data.


## Primary quantity

For algorithm $f$, dealing model $d$, and seed $s$, the analysis uses the manuscript's final evaluation mean $\widehat{J}_{f,d,c,s}$ and computes

```math
\widehat{\varDelta}_L(f,d,s)=\widehat{J}_{f,d,\mathrm{C3},s}-\widehat{J}_{f,d,\mathrm{C1},s},
```
```math
\widehat{\varDelta}_B(d,s)=\widehat{J}_{B,d,\mathrm{C3},s}-\widehat{J}_{B,d,\mathrm{C1},s},
```
and
```math
\widehat{\varGamma}_{f,d,s}=\widehat{\varDelta}_B(d,s)-\widehat{\varDelta}_L(f,d,s).
```

Unhatted contrasts denote population differences of expected returns. Hats denote estimates from finite simulations. The reported $\widehat{\varGamma}_{f,d}$ averages the 20 seed-level $\widehat{\varGamma}_{f,d,s}$ estimates.

All three estimates are exported as `delta_learner`, `delta_basic`, and `capital_gamma`. Positive $\widehat{\varGamma}$ means the estimated improvement was larger for basic strategy than for the learner.

## Independent unit and tests

The complete seed is the independent unit. The primary family contains 12 algorithm-by-deck estimates. For each estimate the code reports:

- the mean, standard deviation, standard error, and 95% Student-$t$ interval across the 20 seed values;
- a one-sample $t$ test of the population null $\varGamma_{f,d}=0$;
- an exact sign-flip test of the mean as a randomization-style robustness check;
- an exact two-sided binomial sign test of direction;
- a Shapiro–Wilk diagnostic, which is reported but is not used to choose a test;
- Holm-adjusted $p$-values within the prespecified 12-comparison family.

The $t$ analysis assumes independent seed estimates and is most directly interpretable when their distribution is approximately normal. The exact sign-flip test requires independent signs that are equally likely to be positive or negative conditional on their magnitudes under its null. Independent distributions symmetric about zero satisfy this condition. A zero mean alone is insufficient. The two-sided sign test drops exact zeros and tests whether positive and negative signs are equally probable among the remaining seeds. It assumes independent signs and uses only their direction. Reporting all three avoids a post-hoc normality-test decision rule.

## Secondary analyses

The code also exports C2-minus-C1 and C3-minus-C2 changes, learning curves, action-use rates, legal-opportunity rates, conditional action-use rates, basic-strategy agreement, paired decision-payoff difference summaries, runtimes, and the running-count interaction

```math
\widehat{I}_{f,s}=\widehat{\varDelta}_L^{\mathrm{count}}(f,s)-\widehat{\varDelta}_L^{\mathrm{base}}(f,s).
```

A positive estimated interaction means that the estimated improvement from C1 to C3 was larger with the public count. The population interaction is $I_f$. Its estimate $\widehat{I}_f$ averages the 20 seed-level estimates. For each test, the six learner-specific running-count interactions form a separate family for Holm adjustment. Diagnostic rounds and state cells are always aggregated to seed-level summaries before uncertainty is calculated. The diagnostic analysis also groups state cells into prespecified decision types, including missed or nonreference use of Double and Split. Categories that do not occur in a seed are represented by zeros before the 20 seed-level values are summarized.

For double and split, conditional use is defined within each seed as

```math
\frac{\text{number of times the action was chosen}}
{\text{number of decisions at which the action was legal}}.
```

The denominator is measured during deterministic final evaluation. The analysis averages the 20 seed-level ratios rather than pooling all decisions.

The exact opening benchmark reports a nonnegative value gap between the exact best first action and the learned first action. The gap is weighted by the probability of each initial deal. Exact optimal continuation follows the first action, so the quantity is not whole-policy regret and is not a substitute for the simulated final return.

The round-normalized paired diagnostic is a sum of signed differences divided by all diagnostic rounds, not the average over disagreements alone. Its finite-shoe interpretation is limited to the current round. A negative individual difference can result from card randomness even if the reference action is best in expectation. The raw exports store the sum of squared differences. Dividing this sum by the number of diagnostic decisions gives the mean squared difference per decision. The reported uncertainty uses the 20 seed summaries.

Detailed definitions and field names are in the [notation guide](NOTATION.md). The analysis manifest also records the main signs, diagnostic denominators, and scope.

## Exact zeros in signed contrasts

In `run_results.csv.gz`, each final evaluation records `total_net_return`, `eval_episodes` and `mean_return`. Checkpoints in `learning_curves.csv.gz` use `independent_eval_total_net_return`, `independent_eval_episodes` and `independent_eval_mean_return`. Under the prescribed one-unit wager and blackjack payout, every round payoff is a multiple of one half, and its recorded total is exact. The analysis forms the primary, action-step and count contrasts from final evaluations using rational arithmetic before converting them to decimal output. This prevents floating-point subtraction from turning an exact zero into a tiny positive or negative value in the sign counts and tests. It does not change the statistical definition, the test assumptions, or the inferential unit. Software-only mean fixtures use their stated decimal values.

## Numerical and input checks

Statistical calculations normalize finite seed values internally before computing variances and test statistics, then restore the original units for means and intervals. This prevents numerical underflow or an absolute tolerance from changing a test after an otherwise equivalent change of units. Zero contrasts retain the exact rational-arithmetic treatment above. The sign-flip comparison uses a floating-point tolerance after normalization.

Event counts in individual task records must be nonnegative integers. Chosen counts cannot exceed legal opportunities, and legal opportunities cannot exceed player decisions. Complete task, seed, checkpoint and opening-state coverage is checked before publication summaries are created. Diagnostic cell visits must reproduce the total decisions. The exact opening verifier reconstructs probabilities, gaps and summaries from the frozen rational action values instead of relying on row counts alone.

If a seed sample has exactly zero variance, its Studentized $t$ statistic is undefined. The CSV leaves the $t$ statistic and its $p$-value blank and records `False` in `t_test_defined`. Exact sign-based tests remain available. Holm adjustment retains the full prespecified family by treating an unavailable $t$-test $p$-value as one internally, then displaying its adjusted result as missing. This avoids reporting an artificial $p=0$ for a constant nonzero sample.
