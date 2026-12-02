# Generated outputs

The article uses the [publication dataset](../publication/README.md). It contains the first primary execution’s outputs, the secondary results and both successful repeat reports. The [display map](../publication/DISPLAY_SOURCES.md) distinguishes final evaluations, checkpoints and opening diagnostics.


The [frozen primary reference](../results/README.md) uses `results/tables/`, `results/figures/` and `results/exports/`. For reproduction of an experiment, the paths below are relative to the run directory created by the primary workflow. That directory also holds the fitted models, task checkpoints and diagnostic sidecars.

`blackjack-study prepare` creates `protocol/protocol.json`, the execution manifest `protocol/tasks.jsonl`, and a corresponding `protocol/tasks.csv` for inspection. Each task writes one strict JSON checkpoint, one learned-model directory when applicable, and one decision-diagnostic sidecar for a base-observation learned run. Each learned infinite-deck run also writes an exact first-action benchmark sidecar.

`blackjack-study export` writes six analysis inputs:

- `exports/run_results.csv`;
- `exports/learning_curves.csv`;
- `exports/diagnostic_summary.csv`;
- `exports/diagnostic_state_cells.csv`;
- `exports/opening_first_action_summary.csv`;
- `exports/opening_first_action_states.csv`.

It also writes `exports/export_manifest.json` with row counts and SHA-256 checksums.

`blackjack-analyze` creates 16 tables in `analysis/tables/`:

- seed-level and summary values for `capital_gamma`;
- seed-level and summary action-step changes;
- seed-level and summary running-count interactions;
- descriptive condition-level performance;
- averaged learning curves;
- diagnostic summaries across the 20 seeds for each learner, dealing model, action setting and metric (`diagnostic_seed_summary.csv`, 216 rows). The 720 individual run summaries are in `exports/diagnostic_summary.csv`;
- seed-level and summary diagnostic decision types, with zero-filled categories;
- seed-level and summary chosen/legal-opportunity measures for double and split;
- seed-level and summary exact opening-action gaps;
- runtime summaries.

Every figure is saved as both a 600-dpi PNG and a vector PDF in `analysis/figures/`. The ten figure stems are `capital_gamma`, `condition_performance_infinite`, `condition_performance_finite_6deck`, `learning_curves_infinite`, `learning_curves_finite_6deck`, `running_count_learning_curves`, `running_count_interaction`, `decision_diagnostics`, `added_action_use`, and `opening_first_action_gap`. The analysis manifest records the convention for `capital_gamma`, the inferential unit, statistical tests, descriptive protocol and figure-style identifiers, and output hashes. It also records the source hashes and software environment used for analysis, with checksums of the frozen protocol, export manifest, and six input tables. Analysis requires the frozen runtime source, direct dependency versions, Python version, and exact opening-table checksums to match before it creates outputs. Host details and executable aliases may differ across cluster nodes. See the [figure guide](FIGURES.md) for the axes, units and uncertainty intervals.

The paired diagnostic exports the sum, squared sum, signs and normalized summaries of the individual decision differences. For example, `paired_payoff_difference_per_round` divides the total by all dealt diagnostic rounds. The paired diagnostic and the count contrasts (`delta_learner_base`, `delta_learner_count` and `count_interaction`) use simulated rounds. The opening calculation is exact for each fitted independent-draw policy. `opening_first_action_gap_per_round` weights the action gaps by their opening probabilities. `opening_first_action_gap_given_decision` divides that value by the probability of reaching a decision. `optimal_first_action_rate` gives equal weight to each distinct opening observation. The reported intervals for these opening measures describe variation across the 20 fits. See the [notation guide](NOTATION.md). The analysis manifest distinguishes the seed-level notation from the notation for the mean across seeds.

Final and checkpoint evaluations also export the total net payoff. The result checker verifies that total divided by the round count reproduces the mean. Signed analysis contrasts use these totals and counts to preserve exact zeros. The raw win, push and loss rates classify each dealt round by the sign of its total net payoff across all player hands. Wager summaries, count-level visits and diagnostic squared sums are descriptive records.

In `run_results.csv`, `return_se`, `return_ci95_low` and `return_ci95_high` describe uncertainty within one final evaluation. Under independent draws, the calculation uses individual round returns. In the six-deck game, it groups rounds from the same shoe to compute a cluster-adjusted standard error. The `uncertainty_unit` field records `round` or `shoe`. The archived interval uses a Student $t$ critical value with `cluster_count - 1` degrees of freedom, where `cluster_count` counts rounds or shoes, respectively. The corresponding checkpoint fields in `learning_curves.csv` have the prefix `independent_eval_`. The manuscript and supplement calculate their return intervals across the 20 seed estimates, with 19 degrees of freedom.

Before reusing a completed formal task, the worker verifies the checkpoint, saved-model digest, diagnostic context and statistics, and exact opening sidecar when applicable. The same verification runs before a newly completed worker returns success. Every curve row must match its task's algorithm, action setting, dealing model, seed, observation, and protocol. Recorded overshoots must agree with the actual decision counts, which cannot decrease between checkpoints. DQN curve evaluations occur at the exact planned counts. For final and curve evaluations, action counts must be integers that sum to the number of decisions. Chosen actions cannot exceed legal opportunities, legal opportunities cannot exceed decisions, and all reported action rates must reproduce these counts. Zero legal opportunities require a null chosen/legal rate. Final public-count visits must also match the dealing model. Diagnostic averages and rates must reproduce their recorded counts and sums. Cell payoff differences must also equal the reference-branch payout sum minus the learned-first-action payout sum.

Tabular learners stop after completing the round that reaches a training or checkpoint budget. Verification rejects an overshoot that cannot fit in one round. A conservative upper bound is 20 player decisions without splits and 83 with at most three splits. Every card is worth at least one, so a two-card hand permits at most 20 further decisions before it must finish. Three splits allow at most four final hands and add three split decisions. Therefore, recorded overshoots must be less than 20 in C1 and C2 and less than 83 in C3. The final learning-curve row must also have the same actual training count as the final policy.

Neural final results record `training_device`, `torch_num_threads`, `torch_deterministic_algorithms`, and `torch_deterministic_warn_only`. Verification requires CPU, one thread, strict determinism enabled, and warning mode disabled for DQN and PPO. PPO also records `n_steps`, which must equal 1,600. Its learning-curve checkpoints must occur at the first completed rollout at or after each planned decision count. Dependency versions, source hashes, and requested and loaded cluster modules are recorded for reproducibility. On Linux, the execution record uses the CPU model name from `/proc/cpuinfo` when available. It falls back to the platform's processor or architecture description when that information cannot be read.

DQN rejects nonfinite raw action values, Bellman targets, losses, and gradient norms. A failed numerical update raises an error before the optimizer step rather than producing a completed experiment record.

An invalid existing checkpoint stops the task rather than triggering an automatic overwrite. Preserve the affected artifacts outside the active run directory, investigate the cause, and rerun that task from the beginning. Never repair numerical outputs manually. If tracked source or dependency settings change after task artifacts exist, prepare a new run directory. Before any checkpoint, model, diagnostic or opening-benchmark artifact exists, `blackjack-study prepare --run-dir RUN_DIR --replace` can replace the preparation in place.

Repeating preparation without changing the source or study settings accepts a compatible host and preserves the original preparation record. Direct dependency versions and the Python version must still match. The actual environment for every executed task is recorded separately.
