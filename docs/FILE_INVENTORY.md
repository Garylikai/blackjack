# Repository files

Use [the main README](../README.md) for installation and [the two-stage SeaWulf workflow](../followup/README.md#run-on-seawulf) to run both experiments. The [display source map](../publication/DISPLAY_SOURCES.md) identifies the files for every numbered table and figure in the article and supplement. The [CSV inventory](../publication/DATA_INDEX.md) reports row counts.

| Location | Purpose |
| --- | --- |
| [src/blackjack_rl](../src/blackjack_rl) | Game rules, observations, learners, evaluation, exact calculations, primary experiment and analysis. Surrender and insurance are tested engine options but are disabled in the study. |
| [followup](../followup/README.md) | Secondary experiment design, fitted-policy audits, additional training, seed comparisons, tests, and Slurm orchestration. |
| [slurm](../slurm) | Workers and controller for the primary experiment on its own. |
| [tests](../tests) and [scripts](../scripts) | Regression tests, simulator and reference audits, short training and reloading checks, and comparison of two complete primary runs. |
| [publication](../publication/README.md) | The data and timings used in the article, scripts for numerical CSVs and figures, execution source records, and both formal repeat reports. Use the records here when citing the results. |
| [results](../results/README.md) | Frozen primary reference exports, summaries and figures. The secondary workflow checks the freshly run primary scientific results against these exports before proceeding. |
| [docs](.) | Primary protocol, statistical analysis, mathematical notation, software checks, and cluster instructions. |
| Root files | Installation, pinned dependencies, test discovery, citation metadata, Git settings, and the MIT license. |

The complete raw run directories and fitted model files are not distributed. The saved seed-level outputs can be used without retraining. To verify the published study inputs and outputs, run `python -m publication.verify` from the repository root.

## Files by directory

Each section lists the paths in the distributed checkout. In a Git clone, `git ls-files` prints the same list for the checked-out commit.

<details>
<summary>Root (9 files)</summary>

- `.gitattributes`
- `.gitignore`
- `CITATION.cff`
- `LICENSE`
- `README.md`
- `pyproject.toml`
- `pytest.ini`
- `requirements-dev.txt`
- `requirements.txt`

</details>

<details>
<summary>docs (8 files)</summary>

- `docs/CODE_CHECKS.md`
- `docs/FIGURES.md`
- `docs/FILE_INVENTORY.md`
- `docs/NOTATION.md`
- `docs/OUTPUTS.md`
- `docs/PROTOCOL.md`
- `docs/SEAWULF.md`
- `docs/STATISTICAL_ANALYSIS.md`

</details>

<details>
<summary>followup (18 files)</summary>

- `followup/README.md`
- `followup/__init__.py`
- `followup/__main__.py`
- `followup/analysis.py`
- `followup/bundle.py`
- `followup/design.py`
- `followup/figures.py`
- `followup/job.slurm`
- `followup/neural.py`
- `followup/observations.py`
- `followup/outputs.py`
- `followup/preflight.py`
- `followup/reference.py`
- `followup/storage.py`
- `followup/submit.sh`
- `followup/tabular.py`
- `followup/test_followup.py`
- `followup/workers.py`

</details>

<details>
<summary>publication (112 files)</summary>

- `publication/DATA_INDEX.md`
- `publication/DISPLAY_SOURCES.md`
- `publication/README.md`
- `publication/SHA256SUMS.txt`
- `publication/__init__.py`
- `publication/data/exports/diagnostic_state_cells.csv.gz`
- `publication/data/exports/diagnostic_summary.csv.gz`
- `publication/data/exports/learning_curves.csv.gz`
- `publication/data/exports/opening_first_action_states.csv.gz`
- `publication/data/exports/opening_first_action_summary.csv.gz`
- `publication/data/exports/run_results.csv.gz`
- `publication/data/followup/action_gains_by_seed.csv`
- `publication/data/followup/count_sign_magnitudes.csv`
- `publication/data/followup/evaluation_feature_bins.csv`
- `publication/data/followup/execution_times.csv`
- `publication/data/followup/feature_bin_visits.csv`
- `publication/data/followup/importance_weights.csv.gz`
- `publication/data/followup/long_curve_summary.csv`
- `publication/data/followup/long_learning_curve.csv`
- `publication/data/followup/neural_action_selection.csv`
- `publication/data/followup/neural_probes.csv`
- `publication/data/followup/neural_training_states.csv.gz`
- `publication/data/followup/paired_and_direct_returns.csv`
- `publication/data/followup/primary_returns_and_action_use.csv`
- `publication/data/followup/real_and_unrelated_bins.csv`
- `publication/data/followup/reference_openings.csv`
- `publication/data/followup/run_details.csv`
- `publication/data/followup/seed_estimates.csv`
- `publication/data/followup/seed_summary.csv`
- `publication/data/followup/tie_evaluation.csv`
- `publication/data/followup/tie_reversals.csv`
- `publication/data/followup/training_bin_coverage.csv`
- `publication/data/followup/training_bin_transitions.csv`
- `publication/data/followup/training_bin_visits.csv`
- `publication/data/followup/training_cells.csv.gz`
- `publication/data/followup/training_exposure.csv`
- `publication/data/followup/training_probe_counts.csv`
- `publication/data/followup/training_totals.csv`
- `publication/data/primary/action_opportunity_by_seed.csv`
- `publication/data/primary/action_opportunity_summary.csv`
- `publication/data/primary/action_step_by_seed.csv`
- `publication/data/primary/action_step_summary.csv`
- `publication/data/primary/capital_gamma_by_seed.csv`
- `publication/data/primary/capital_gamma_summary.csv`
- `publication/data/primary/count_interaction_by_seed.csv`
- `publication/data/primary/count_interaction_summary.csv`
- `publication/data/primary/descriptive_performance.csv`
- `publication/data/primary/diagnostic_decision_type_by_seed.csv`
- `publication/data/primary/diagnostic_decision_type_summary.csv`
- `publication/data/primary/diagnostic_seed_summary.csv`
- `publication/data/primary/learning_curve_summary.csv`
- `publication/data/primary/opening_first_action_by_seed.csv`
- `publication/data/primary/opening_first_action_summary.csv`
- `publication/data/primary/runtime_summary.csv`
- `publication/display_data.py`
- `publication/figures/added_action_use.pdf`
- `publication/figures/added_action_use.png`
- `publication/figures/broader_implications.pdf`
- `publication/figures/broader_implications.png`
- `publication/figures/budget_effect.pdf`
- `publication/figures/budget_effect.png`
- `publication/figures/capital_gamma.pdf`
- `publication/figures/capital_gamma.png`
- `publication/figures/condition_performance_finite_6deck.pdf`
- `publication/figures/condition_performance_finite_6deck.png`
- `publication/figures/condition_performance_infinite.pdf`
- `publication/figures/condition_performance_infinite.png`
- `publication/figures/decision_diagnostics.pdf`
- `publication/figures/decision_diagnostics.png`
- `publication/figures/double_training_and_evaluation.pdf`
- `publication/figures/double_training_and_evaluation.png`
- `publication/figures/learning_curves_finite_6deck.pdf`
- `publication/figures/learning_curves_finite_6deck.png`
- `publication/figures/learning_curves_infinite.pdf`
- `publication/figures/learning_curves_infinite.png`
- `publication/figures/long_learning_curves.pdf`
- `publication/figures/long_learning_curves.png`
- `publication/figures/observation_controls.pdf`
- `publication/figures/observation_controls.png`
- `publication/figures/opening_first_action_gap.pdf`
- `publication/figures/opening_first_action_gap.png`
- `publication/figures/paired_and_direct_returns.pdf`
- `publication/figures/paired_and_direct_returns.png`
- `publication/figures/running_count_interaction.pdf`
- `publication/figures/running_count_interaction.png`
- `publication/figures/running_count_learning_curves.pdf`
- `publication/figures/running_count_learning_curves.png`
- `publication/make_conceptual_figure.py`
- `publication/print_figures.py`
- `publication/records/followup_complete.json`
- `publication/records/followup_tasks.json`
- `publication/records/output_source_changes.json`
- `publication/records/primary_analysis_manifest.json`
- `publication/records/primary_export_manifest.json`
- `publication/records/primary_protocol.json`
- `publication/records/primary_repeat.json`
- `publication/records/public_metadata.json`
- `publication/records/secondary_repeat.json`
- `publication/records/secondary_source_hashes.json`
- `publication/render.py`
- `publication/tables/control_effects.csv`
- `publication/tables/count_bin_coverage.csv`
- `publication/tables/followup_task_times.csv`
- `publication/tables/long_budget.csv`
- `publication/tables/neural_double_rates.csv`
- `publication/tables/off_policy_update_probes.csv`
- `publication/tables/opening_hand_probes.csv`
- `publication/tables/paired_and_direct_summary.csv`
- `publication/tables/returns_and_actions.csv`
- `publication/tables/training_experience.csv`
- `publication/test_verify.py`
- `publication/verify.py`

</details>

<details>
<summary>results (50 files)</summary>

- `results/README.md`
- `results/exports/diagnostic_state_cells.csv.gz`
- `results/exports/diagnostic_summary.csv.gz`
- `results/exports/learning_curves.csv.gz`
- `results/exports/opening_first_action_states.csv.gz`
- `results/exports/opening_first_action_summary.csv.gz`
- `results/exports/run_results.csv.gz`
- `results/figures/added_action_use.pdf`
- `results/figures/added_action_use.png`
- `results/figures/capital_gamma.pdf`
- `results/figures/capital_gamma.png`
- `results/figures/condition_performance_finite_6deck.pdf`
- `results/figures/condition_performance_finite_6deck.png`
- `results/figures/condition_performance_infinite.pdf`
- `results/figures/condition_performance_infinite.png`
- `results/figures/decision_diagnostics.pdf`
- `results/figures/decision_diagnostics.png`
- `results/figures/learning_curves_finite_6deck.pdf`
- `results/figures/learning_curves_finite_6deck.png`
- `results/figures/learning_curves_infinite.pdf`
- `results/figures/learning_curves_infinite.png`
- `results/figures/opening_first_action_gap.pdf`
- `results/figures/opening_first_action_gap.png`
- `results/figures/running_count_interaction.pdf`
- `results/figures/running_count_interaction.png`
- `results/figures/running_count_learning_curves.pdf`
- `results/figures/running_count_learning_curves.png`
- `results/manifest.json`
- `results/provenance/analysis_manifest.json`
- `results/provenance/environment.json`
- `results/provenance/export_manifest.json`
- `results/provenance/reproduction-comparison.json`
- `results/provenance/source_annotations.json`
- `results/provenance/source_sha256.json`
- `results/tables/action_opportunity_by_seed.csv`
- `results/tables/action_opportunity_summary.csv`
- `results/tables/action_step_by_seed.csv`
- `results/tables/action_step_summary.csv`
- `results/tables/capital_gamma_by_seed.csv`
- `results/tables/capital_gamma_summary.csv`
- `results/tables/count_interaction_by_seed.csv`
- `results/tables/count_interaction_summary.csv`
- `results/tables/descriptive_performance.csv`
- `results/tables/diagnostic_decision_type_by_seed.csv`
- `results/tables/diagnostic_decision_type_summary.csv`
- `results/tables/diagnostic_seed_summary.csv`
- `results/tables/learning_curve_summary.csv`
- `results/tables/opening_first_action_by_seed.csv`
- `results/tables/opening_first_action_summary.csv`
- `results/tables/runtime_summary.csv`

</details>

<details>
<summary>scripts (6 files)</summary>

- `scripts/audit_reference_policy.py`
- `scripts/audit_simulator.py`
- `scripts/compare_blackjack_runs.py`
- `scripts/smoke_workflow.py`
- `scripts/verify_code.py`
- `scripts/verify_results.py`

</details>

<details>
<summary>slurm (3 files)</summary>

- `slurm/blackjack_array.slurm`
- `slurm/blackjack_finalize.slurm`
- `slurm/submit_blackjack.sh`

</details>

<details>
<summary>src (31 files)</summary>

- `src/blackjack_rl/__init__.py`
- `src/blackjack_rl/agents/__init__.py`
- `src/blackjack_rl/agents/deep.py`
- `src/blackjack_rl/agents/masked_dqn.py`
- `src/blackjack_rl/agents/tabular.py`
- `src/blackjack_rl/analysis/__init__.py`
- `src/blackjack_rl/analysis/plots.py`
- `src/blackjack_rl/analysis/study.py`
- `src/blackjack_rl/diagnostics/__init__.py`
- `src/blackjack_rl/diagnostics/decisions.py`
- `src/blackjack_rl/diagnostics/opening.py`
- `src/blackjack_rl/engine/__init__.py`
- `src/blackjack_rl/engine/actions/__init__.py`
- `src/blackjack_rl/engine/actions/double.py`
- `src/blackjack_rl/engine/actions/insurance.py`
- `src/blackjack_rl/engine/actions/split.py`
- `src/blackjack_rl/engine/actions/surrender.py`
- `src/blackjack_rl/engine/base.py`
- `src/blackjack_rl/engine/finite_shoe.py`
- `src/blackjack_rl/env.py`
- `src/blackjack_rl/experiments/__init__.py`
- `src/blackjack_rl/experiments/conditions.py`
- `src/blackjack_rl/experiments/evaluation.py`
- `src/blackjack_rl/experiments/learning_curves.py`
- `src/blackjack_rl/experiments/primary.py`
- `src/blackjack_rl/experiments/reference.py`
- `src/blackjack_rl/experiments/seeding.py`
- `src/blackjack_rl/experiments/study.py`
- `src/blackjack_rl/validation/__init__.py`
- `src/blackjack_rl/validation/opening_oracle.py`
- `src/blackjack_rl/validation/oracle.py`

</details>

<details>
<summary>tests (23 files)</summary>

- `tests/test_action_opportunities.py`
- `tests/test_analysis_convention.py`
- `tests/test_analysis_validation.py`
- `tests/test_blackjack_engine.py`
- `tests/test_blackjack_scenarios.py`
- `tests/test_decision_diagnostics.py`
- `tests/test_evaluate_protocol.py`
- `tests/test_exact_oracle.py`
- `tests/test_final_protocol.py`
- `tests/test_finite_deck.py`
- `tests/test_learning_curves.py`
- `tests/test_opening_benchmark.py`
- `tests/test_opening_integrity.py`
- `tests/test_protocol_conditions.py`
- `tests/test_protocol_env.py`
- `tests/test_public_source.py`
- `tests/test_publication_figures.py`
- `tests/test_reference_policies.py`
- `tests/test_release_integrity.py`
- `tests/test_sb3_integration.py`
- `tests/test_sb3_masked_dqn.py`
- `tests/test_slurm_submission.py`
- `tests/test_tabular_agents.py`

</details>
