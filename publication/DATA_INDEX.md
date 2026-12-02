# CSV inventory

Row counts exclude the header. Each filename links to the distributed file. The [display source map](DISPLAY_SOURCES.md) identifies the data behind each manuscript and supplementary table and figure. The seed-level confidence intervals in the publication displays use 20 seeds.

## Primary raw exports

| File | Rows |
| --- | ---: |
| [diagnostic_state_cells.csv.gz](data/exports/diagnostic_state_cells.csv.gz) | 844,700 |
| [diagnostic_summary.csv.gz](data/exports/diagnostic_summary.csv.gz) | 720 |
| [learning_curves.csv.gz](data/exports/learning_curves.csv.gz) | 19,200 |
| [opening_first_action_states.csv.gz](data/exports/opening_first_action_states.csv.gz) | 102,000 |
| [opening_first_action_summary.csv.gz](data/exports/opening_first_action_summary.csv.gz) | 360 |
| [run_results.csv.gz](data/exports/run_results.csv.gz) | 1,320 |

## Primary analysis tables

| File | Rows |
| --- | ---: |
| [action_opportunity_by_seed.csv](data/primary/action_opportunity_by_seed.csv) | 720 |
| [action_opportunity_summary.csv](data/primary/action_opportunity_summary.csv) | 216 |
| [action_step_by_seed.csv](data/primary/action_step_by_seed.csv) | 720 |
| [action_step_summary.csv](data/primary/action_step_summary.csv) | 36 |
| [capital_gamma_by_seed.csv](data/primary/capital_gamma_by_seed.csv) | 240 |
| [capital_gamma_summary.csv](data/primary/capital_gamma_summary.csv) | 12 |
| [count_interaction_by_seed.csv](data/primary/count_interaction_by_seed.csv) | 120 |
| [count_interaction_summary.csv](data/primary/count_interaction_summary.csv) | 6 |
| [descriptive_performance.csv](data/primary/descriptive_performance.csv) | 66 |
| [diagnostic_decision_type_by_seed.csv](data/primary/diagnostic_decision_type_by_seed.csv) | 3,600 |
| [diagnostic_decision_type_summary.csv](data/primary/diagnostic_decision_type_summary.csv) | 1,080 |
| [diagnostic_seed_summary.csv](data/primary/diagnostic_seed_summary.csv) | 216 |
| [learning_curve_summary.csv](data/primary/learning_curve_summary.csv) | 960 |
| [opening_first_action_by_seed.csv](data/primary/opening_first_action_by_seed.csv) | 360 |
| [opening_first_action_summary.csv](data/primary/opening_first_action_summary.csv) | 54 |
| [runtime_summary.csv](data/primary/runtime_summary.csv) | 24 |

## Secondary analysis tables

| File | Rows | Contents |
| --- | ---: | --- |
| [action_gains_by_seed.csv](data/followup/action_gains_by_seed.csv) | 540 | C3 minus C1 gains for the learner and basic strategy at each seed, with the change in learner gain relative to the original base-observation fit |
| [count_sign_magnitudes.csv](data/followup/count_sign_magnitudes.csv) | 18 | Number of negative, zero and positive seed-level count interactions and their mean signed value within each group |
| [evaluation_feature_bins.csv](data/followup/evaluation_feature_bins.csv) | 1,000 | Counts of final-evaluation decisions by bin for tabular policies with the real or unrelated count |
| [execution_times.csv](data/followup/execution_times.csv) | 1,440 | Measured task durations and scheduler information |
| [feature_bin_visits.csv](data/followup/feature_bin_visits.csv) | 1,000 | Counts of training decisions by input bin for tabular policies with the real or unrelated count |
| [importance_weights.csv.gz](data/followup/importance_weights.csv.gz) | 113,769 | Sums of update weights and squared weights, and effective sample size, for updated off-policy entries under the alternative schedule |
| [long_curve_summary.csv](data/followup/long_curve_summary.csv) | 60 | Means and intervals for longer-budget checkpoint evaluations |
| [long_learning_curve.csv](data/followup/long_learning_curve.csv) | 1,200 | Seed-level checkpoints during longer training |
| [neural_action_selection.csv](data/followup/neural_action_selection.csv) | 8,960 | Training action selections grouped by their source |
| [neural_probes.csv](data/followup/neural_probes.csv) | 14,240 | DQN scores and PPO probabilities for legal actions at specified openings |
| [neural_training_states.csv.gz](data/followup/neural_training_states.csv.gz) | 1,030,104 | Number of selections for each observed neural state and action during training |
| [paired_and_direct_returns.csv](data/followup/paired_and_direct_returns.csv) | 720 | Paired basic-action advantage and direct basic-strategy-minus-learner return difference, both per dealt round, for each seed |
| [primary_returns_and_action_use.csv](data/followup/primary_returns_and_action_use.csv) | 84 | Summary of primary policy returns and conditional action choices |
| [real_and_unrelated_bins.csv](data/followup/real_and_unrelated_bins.csv) | 1,000 | Number of training decisions for each combination of real and unrelated count bins |
| [reference_openings.csv](data/followup/reference_openings.csv) | 2,470 | 850 exact independent-draw checks, 540 six-deck C3 chart checks and 1,080 six-deck checks of the restricted rules in C1 and C2 |
| [run_details.csv](data/followup/run_details.csv) | 1,440 | Training rounds, decisions, tabular value updates or neural optimizer steps, final evaluations and fitted-policy hashes for each task |
| [seed_estimates.csv](data/followup/seed_estimates.csv) | 30,080 | Scientific estimates and paired changes before aggregation over seeds |
| [seed_summary.csv](data/followup/seed_summary.csv) | 1,504 | Means and marginal intervals across seeds |
| [tie_evaluation.csv](data/followup/tie_evaluation.csv) | 240 | Reversed-order evaluations for SARSA and Q-learning |
| [tie_reversals.csv](data/followup/tie_reversals.csv) | 720 | Decision counts, changed actions and the two directions of hit/stand disagreement by trajectory and tie order |
| [training_bin_coverage.csv](data/followup/training_bin_coverage.csv) | 1,000 | Tabular training cells and update counts within count bins |
| [training_bin_transitions.csv](data/followup/training_bin_transitions.csv) | 10,210 | Counts of observed transitions between count bins |
| [training_bin_visits.csv](data/followup/training_bin_visits.csv) | 2,200 | Training visits by named bin and feature |
| [training_cells.csv.gz](data/followup/training_cells.csv.gz) | 2,326,807 | Training opportunities, selections and updates for individual tabular state–action pairs |
| [training_exposure.csv](data/followup/training_exposure.csv) | 6,400 | Selections and legal opportunities for each action in the first 20,000 training decisions and afterward in instrumented fits |
| [training_probe_counts.csv](data/followup/training_probe_counts.csv) | 41,840 | Visits and action exposure at specified encoded observations |
| [training_totals.csv](data/followup/training_totals.csv) | 3,520 | Selections and legal opportunities for each action over a complete tabular training run |

The alternative exploration schedule for off-policy Monte Carlo compares C3 with C2. Its individual-seed estimates are labeled `C3_minus_C2` in `seed_estimates.csv`. The corresponding estimates and intervals across seeds are in `seed_summary.csv`.

## Publication display data

| File | Rows |
| --- | ---: |
| [control_effects.csv](tables/control_effects.csv) | 38 |
| [count_bin_coverage.csv](tables/count_bin_coverage.csv) | 20 |
| [followup_task_times.csv](tables/followup_task_times.csv) | 8 |
| [long_budget.csv](tables/long_budget.csv) | 6 |
| [neural_double_rates.csv](tables/neural_double_rates.csv) | 8 |
| [off_policy_update_probes.csv](tables/off_policy_update_probes.csv) | 32 |
| [opening_hand_probes.csv](tables/opening_hand_probes.csv) | 80 |
| [paired_and_direct_summary.csv](tables/paired_and_direct_summary.csv) | 36 |
| [returns_and_actions.csv](tables/returns_and_actions.csv) | 14 |
| [training_experience.csv](tables/training_experience.csv) | 36 |
