# Numerical sources for the manuscript and supplement

The tables below use filenames from the public repository. **Primary** refers to [primary analysis tables](data/primary/), **Secondary** to [follow-up analysis tables](data/followup/), **Exports** to [primary raw exports](data/exports/), and **Display** to [publication display data](tables/). The [CSV inventory](DATA_INDEX.md) links to each individual file. Each [figure](figures/) is available as both a PNG and a PDF under the listed stem.

The separate CSV archive stores uncompressed files in `primary/analysis`, `followup/analysis`, `primary/exports` and `display`, respectively. Its README describes the administrative fields removed from the public copy.

| Main table | Contents | Numerical or rule source |
| --- | --- | --- |
| 1 | Blackjack rules and restrictions | `src/blackjack_rl/engine/base.py`, `src/blackjack_rl/experiments/conditions.py` and the primary protocol |
| 2 | Learning methods and training settings | `src/blackjack_rl/agents/`, `src/blackjack_rl/experiments/` and `publication/records/primary_protocol.json` |
| 3 | C1, C2 and C3 net returns and conditional Double/Split use | Display `returns_and_actions.csv`; Secondary `primary_returns_and_action_use.csv`; Primary `descriptive_performance.csv` and `action_opportunity_summary.csv` |
| 4 | Basic-strategy gain minus learner gain | Primary `capital_gamma_by_seed.csv` and `capital_gamma_summary.csv` |
| 5 | Finite-shoe running-count interactions | Primary `count_interaction_by_seed.csv` and `count_interaction_summary.csv` |

| Appendix table | Contents | Source |
| --- | --- | --- |
| A1 | Primary protocol | `publication/records/primary_protocol.json` and `docs/PROTOCOL.md` |
| A2 | Hard totals | Study policy in `src/blackjack_rl/experiments/reference.py` and sources in Appendix B; Secondary `reference_openings.csv` checks opening choices |
| A3 | Soft totals, independent draws | Same policy and opening checks |
| A4 | Soft totals, six-deck shoe | Same policy and opening checks |
| A5 | Splitting pairs | Same policy and opening checks |
| A6 | Rules for unavailable actions | `src/blackjack_rl/experiments/reference.py`; `followup/reference.py` and Secondary `reference_openings.csv` document the opening audit |
| A7 | Primary contrast by seed | Primary `capital_gamma_by_seed.csv` |
| A8 | Count interaction by seed | Primary `count_interaction_by_seed.csv` |
| A9 | Computing environment and allocation | `publication/records/primary_protocol.json`, Exports `run_results.csv.gz`, Secondary `execution_times.csv` and the resource requests in `followup/submit.sh` |
| A10 | Threshold-17 fallback counts and evaluated decisions for the four tabular learners | Exports `run_results.csv.gz` |

| Supplementary table | Contents | CSV source |
| --- | --- | --- |
| S1 | DQN scores, PPO probabilities and training experience at six primary C3 openings with the base observation | Display `opening_hand_probes.csv`; Secondary `neural_probes.csv` and `training_probe_counts.csv` |
| S2 | Computation time by secondary task type | Display `followup_task_times.csv`; Secondary `execution_times.csv` |
| S3 | Training rounds, rounds with a player decision, and legal double/split opportunities at 200,000 decisions with the base observation | Display `training_experience.csv`; Secondary `seed_summary.csv`, `run_details.csv`, `training_exposure.csv` and `training_totals.csv` |
| S4 | Absolute returns with intervals | Primary `descriptive_performance.csv` |
| S5 | Double and Split availability and use at evaluation | Primary `action_opportunity_summary.csv` and `action_opportunity_by_seed.csv` |
| S6 | Primary tests and seed summaries | Primary `capital_gamma_summary.csv` |
| S7 | Learner change, basic-strategy change, and basic-strategy change minus learner change for `C2_minus_C1`, `C3_minus_C2` and `C3_minus_C1` | Primary `action_step_by_seed.csv` and `action_step_summary.csv` |
| S8 | Count interaction tests and seed summaries | Primary `count_interaction_summary.csv` |
| S9 | Panel A gives agreement and paired payoff differences per decision and per dealt round. Panel B gives the original learner returns and the percentages of all diagnostic decisions with positive and negative differences | Primary `diagnostic_seed_summary.csv`; Exports `diagnostic_summary.csv.gz` |
| S10 | Agreement and each type of disagreement available under the action setting, with percentage of decisions, visits per dealt diagnostic round, and signed paired payoff contribution per dealt diagnostic round | Primary `diagnostic_decision_type_summary.csv` and `diagnostic_decision_type_by_seed.csv`; Exports `diagnostic_state_cells.csv.gz` |
| S11 | Off-policy MC selections, updates and weight concentration at four C3 openings | Display `off_policy_update_probes.csv`; Secondary `training_probe_counts.csv`, `training_cells.csv.gz` and `importance_weights.csv.gz` |
| S12 | Opening payoff gaps per deal and conditional on a decision, percentage of distinct opening observations at which the fitted policy chooses an optimal action, and total fallback queries | Primary `opening_first_action_summary.csv` summarizes the two gaps and the optimal-action percentage. Sum `opening_benchmark_fallback_count` across the 20 fits in `opening_first_action_by_seed.csv` for each fallback total. Exports `opening_first_action_states.csv.gz` contains the individual opening observations |
| S13 | Final returns at one million decisions and paired budget effects | Display `long_budget.csv`; Secondary `seed_summary.csv` and `action_gains_by_seed.csv` |
| S14 | Real and unrelated count-bin coverage for first-visit MC in the finite shoe | Display `count_bin_coverage.csv`; Secondary `feature_bin_visits.csv`, `training_bin_coverage.csv` and `run_details.csv` |
| S15 | Changes in final return and in the gain from adding actions at 200,000 decisions | Display `control_effects.csv`; Secondary `seed_summary.csv` and `seed_estimates.csv` |
| S16 | Panel A gives median seconds per task. Panel B gives summed task hours for the same primary execution | Primary `runtime_summary.csv`, from Exports `run_results.csv.gz` |

| Figure | PNG/PDF stem | Data |
| --- | --- | --- |
| 1 | `learning_curves_infinite` | Primary `learning_curve_summary.csv` |
| 2 | `learning_curves_finite_6deck` | Primary `learning_curve_summary.csv` |
| 3 | `capital_gamma` | Primary `capital_gamma_summary.csv` |
| 4 | `running_count_interaction` | Primary `count_interaction_summary.csv` |
| 5 | `paired_and_direct_returns` | Display `paired_and_direct_summary.csv`; Secondary `paired_and_direct_returns.csv`; C3 only |
| 6 | `budget_effect` | Secondary `seed_summary.csv`; final evaluations, not checkpoint estimates |
| 7 | `observation_controls` | Secondary `seed_summary.csv` |
| 8 | `broader_implications` | `publication/make_conceptual_figure.py` draws the conceptual diagram. The statement about observed gains in panel (a) summarizes the 12 mean differences in [capital_gamma_summary.csv](data/primary/capital_gamma_summary.csv). |
| S1 | `added_action_use` | Primary `action_opportunity_summary.csv` |
| S2 | `condition_performance_infinite` | Primary `descriptive_performance.csv` |
| S3 | `condition_performance_finite_6deck` | Primary `descriptive_performance.csv` |
| S4 | `running_count_learning_curves` | Primary `learning_curve_summary.csv` |
| S5 | `decision_diagnostics` | Primary `diagnostic_seed_summary.csv`; finite-shoe C3 |
| S6 | `double_training_and_evaluation` | Display `neural_double_rates.csv`; Secondary `seed_summary.csv` and `run_details.csv` |
| S7 | `opening_first_action_gap` | Primary `opening_first_action_summary.csv` |
| S8 | `long_learning_curves` | Secondary `long_curve_summary.csv` and `long_learning_curve.csv`; 2,000 evaluation rounds per checkpoint per fit |

For each statistical test, the 12 prespecified learner-by-dealing-model contrasts and the six running-count interactions form separate families for Holm adjustment. The follow-up controls report descriptive estimates and marginal 95% intervals. The repeat executions use the same seeds to verify reproducibility. See the [statistical analysis guide](../docs/STATISTICAL_ANALYSIS.md).
