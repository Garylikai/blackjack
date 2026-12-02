# Manuscript notation and code fields

The manuscript reserves `f` for an algorithm, `d` for a dealing model, `c` for an action setting, `s` for a training seed, and `a` for an action. Diagnostic formulas suppress fixed algorithm, dealing-model, and seed indexes. The label `L` identifies the learner and `B` identifies basic strategy. Neither label denotes a training loss.

Unhatted $\varDelta_B$, $\varDelta_L$, $\varGamma$, and $I_f$ are population quantities defined through expected returns. Hats mark finite-simulation estimates. Seed-specific estimates are averaged over the 20 seeds to obtain $\widehat{\varGamma}_{f,d}$ and $\widehat{I}_f$. The exported names do not include a literal hat; the table below defines their meanings.

## Quantities and exported fields

| Manuscript quantity | Code field | Definition and scope |
|:---|:---|:---|
| $\widehat{J}_{f,d,c,s}$ | `mean_return` | Mean net payoff across the 20,000 final evaluation rounds for a task |
| $\widehat{\varDelta}_L(f,d,s)$ | `delta_learner` | Learner C3 return minus learner C1 return |
| $\widehat{\varDelta}_B(d,s)$ | `delta_basic` | Basic-strategy C3 return minus basic-strategy C1 return |
| $\widehat{\varGamma}_{f,d,s}$ | `capital_gamma` | `delta_basic - delta_learner`; positive means basic strategy gained more |
| $\widehat{\varDelta}_L^{\mathrm{base}}(f,s)$ | `delta_learner_base` | Finite-shoe learner C3 minus C1 under the ten-feature base observation |
| $\widehat{\varDelta}_L^{\mathrm{count}}(f,s)$ | `delta_learner_count` | Finite-shoe learner C3 minus C1 with the five-level public count |
| $\widehat{I}_{f,s}$ | `count_interaction` | `delta_learner_count - delta_learner_base`; positive means the C1-to-C3 gain was larger with the count |
| $\sum_k D_{c,k}$ | `paired_payoff_difference_sum` | Sum across all encountered diagnostic decisions, including zero differences for agreements |
| $\sum_k D_{c,k}^2$ | `paired_payoff_difference_square_sum` | Sum of squared differences across diagnostic decisions |
| $\widehat{D}_c^{\mathrm{round}}$ | `paired_payoff_difference_per_round` | Sum of differences divided by all 5,000 dealt diagnostic rounds |
| $\widehat{D}_c^{\mathrm{decision}}$ | `paired_payoff_difference_per_decision` | Sum of differences divided by all encountered diagnostic decisions |
| $g_c(o)$ | `first_action_gap` | Exact best opening-action value minus the fitted learner's opening-action value |
| $\overline{g}_c$ | `opening_first_action_gap_per_round` | Sum of $p_c(o)g_c(o)$; rounds with no player decision contribute zero |
| $\overline{g}_c/\sum_o p_c(o)$ | `opening_first_action_gap_given_decision` | Exact opening gap conditional on reaching a player decision |

The three columns `delta_learner`, `delta_basic` and `capital_gamma` have the C3-minus-C1 interpretation above in `capital_gamma_by_seed.csv`. In `action_step_by_seed.csv` the `contrast` column identifies the two settings for each row. The file includes C2 minus C1, C3 minus C2 and C3 minus C1. In the secondary `action_gains_by_seed.csv`, `condition` is `C3_minus_C1`. The alternative off-policy MC contrasts use `condition=C3_minus_C2` in `seed_estimates.csv` and `seed_summary.csv`.

The internal observation identifier `hidden` means the base ten-feature observation. The identifier `running_count` adds the public five-level count. Neither exposes the exact remaining shoe composition.

## Paired diagnostic interpretation

At decision $k$, the code computes $D_{c,k}$ as the payoff after the basic-strategy action minus the payoff after the learned action. Both branches then follow basic strategy. Agreement contributes zero. For differing actions, the function stores the visit-level value in `paired_difference`. The CSVs retain sums, squared sums and counts by task or state cell. The counts `positive_difference_count` and `negative_difference_count` record which branch paid more. Their rates in the task summary divide by all diagnostic decisions.

In `diagnostic_state_cells.csv.gz`, each row groups visits with the same state features and the same pair of policy actions. When the actions agree, `disagreements` and `counterfactual_pairs` are zero. The export uses `0.0` for `paired_payoff_difference_mean_per_disagreement` in these rows. A zero mean based on simulated comparisons has `disagreements > 0`.

For a mean over disagreements across several cells within one seed, sum `paired_payoff_difference_sum` and divide by the sum of `disagreements` if that count is positive. The per-visit and per-round summaries include agreements with a payoff difference of zero. In `diagnostic_summary.csv.gz`, the corresponding fields for the full run are `paired_payoff_difference_per_disagreement` and `disagreement_count`. The study calculates uncertainty across seeds.

The scope field is `diagnostic_scope`:

- `episodic_performance_difference_in_expectation` applies to independent draws. Summing the differences over each round and averaging over all dealt rounds estimates the basic-strategy return minus the learned-policy return per round.
- `within_round_conditional_shoe_diagnostic`: finite shoe; the calculation conditions on visited shoe states and stops at the current round. It does not decompose the complete-policy return gap across successive rounds.

The paired diagnostic runs only for the base-observation learned policies. It cannot directly explain the running-count interaction.

## Exact opening benchmark

The opening tables use dynamic programming with rational arithmetic. The card probabilities are fixed under independent draws, and repeated continuation states reuse cached values. Split calculations track pending hands and the shared remaining split allowance. The dealer hole card is integrated out under the stated peek condition. The tables are not training inputs.

Optimal continuation follows the evaluated first action. The resulting opening gap is not the complete learned-policy return or whole-policy regret. Exact values are reused across algorithms and seeds, but the fitted policies differ, so seed-level opening gaps still vary. Rational fields ending in `_fraction` preserve exact values; decimal exports and plots involve ordinary rounding.

## Standard algorithm notation

The DQN objective $\mathcal{L}(\theta)$ is a training loss. The PPO objective $L^{\mathrm{CLIP}}(\theta)$ is the clipped actor objective. The theoretical action value is $q_\pi(x,a)$, while the learned table or network is $Q(O,a)$ or $Q(O,a;\theta)$. The return symbols $G_t$ and $G_{c,k}^{B}(a)$ refer to payoffs, not opening gaps. The discount factor $\gamma=1$ differs from the primary comparison $\varGamma$.

The observation mappings are $\phi_0$ for the ten base features and $\phi_1$ for those features plus the count level. The mapping index is $i$, the hand-payout index is $j$, and $f$ indexes the algorithm. Network parameter notation uses $Q(O,a;\theta)$, $\pi(a|O;\theta)$, $\pi(a|O;\theta_{\mathrm{old}})$, and $v(O;\psi)$. The PPO clipping threshold is $\epsilon_{\mathrm{clip}}$. The local maximum $Q_{\max}$ in evaluation is taken over legal entries that received an update.

Copied diagnostic rounds inherit the current random-generator state and remaining ordered shoe. They do not start a newly reseeded shoe. After a Split, exact opening continuation can use publicly known pending hands and remaining Split opportunities, while integrating out the hidden dealer hole card.

## Comments at implementation definitions

The mathematical quantities are also identified next to their definitions in Python. Names that describe files, scheduler settings or array positions do not need a manuscript symbol.

| Internal variable | Manuscript notation | Location |
|:---|:---|:---|
| `gamma` | $\gamma=1$ | Tabular and neural training arguments |
| `alpha`, `epsilon` | $\alpha$, $\epsilon$ | TD step size and tabular exploration arguments |
| `q` | $Q(O,a)$ | Tabular empirical action-value tables |
| `visit_counts` | $N(O,a)$ | Number of updates, distinct from action selections |
| `cumulative_weights`, `importance_weight` | $C(O,a)$, $W$ | Weighted off-policy MC |
| `returns`, `return_value` | $G_t$ | MC returns |
| `target_q_values`, `current_q_values`, `loss` | $Y_t$, $Q(O,a;\theta)$, $\mathcal{L}(\theta)$ | Masked DQN update |
| PPO `model` | $\pi(a\mid O;\theta)$ and $v(O;\psi)$ | SB3-contrib owns the actor/critic parameters and optimization |
| `mean_return` | $\widehat{J}_{f,d,c,s}$ | Common final evaluation |
| `estimated_delta_learner`, `estimated_delta_basic` | $\widehat{\varDelta}_L(f,d,s)$, $\widehat{\varDelta}_B(d,s)$ | Seed-level changes estimated from final evaluations |
| `estimated_delta_learner_base`, `estimated_delta_learner_count` | $\widehat{\varDelta}_L^{\mathrm{base}}(f,s)$, $\widehat{\varDelta}_L^{\mathrm{count}}(f,s)$ | Count-extension changes estimated from final evaluations |
| `estimated_capital_gamma` | $\widehat{\varGamma}_{f,d,s}$ | Analysis of the primary contrast |
| `estimated_count_interaction` | $\widehat{I}_{f,s}$ | Analysis of the count extension |
| `reference_value`, `learned_value` | $G^B_{c,k}(a_{B,c,k})$, $G^B_{c,k}(a_{L,c,k})$ | Paired diagnostic branch payoffs |
| `paired_difference`, `difference_sum`, `difference_square_sum` | $D_{c,k}$, $\sum_k D_{c,k}$, $\sum_k D_{c,k}^2$ | Paired diagnostics |
| `value_map`, `weight`, `gap`, `decision_mass` | $q_c^*(o,a)$, $p_c(o)$, $g_c(o)$, $\sum_o p_c(o)$ | Exact opening benchmark |

Third-party API names follow their libraries. Mathematical comments and docstrings use LaTeX enclosed in `$...$`, with the same symbols as the manuscript. Code identifiers and tool directives use their literal Python spelling. In particular, the discount parameter `gamma` represents $\gamma$, while `capital_gamma` represents the estimated contrast $\widehat{\varGamma}_{f,d,s}$.

## Figure symbol variants

The four formula-bearing axes in the ten primary figures use `MANUSCRIPT_MATH_LABELS` in the [primary plotting code](../src/blackjack_rl/analysis/plots.py). The primary comparison uses $\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$, and the count comparison uses $\widehat{I}=\widehat{\varDelta}_L^{\mathrm{count}}-\widehat{\varDelta}_L^{\mathrm{base}}$. The `amsmath` variant Greek capitals are italic. The figure renderer maps the unsupported variant commands to the corresponding supported mathematical italic glyphs. Exported CSV field names use descriptive ASCII names. See the [primary figure guide](FIGURES.md) for rendering details.
