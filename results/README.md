# Study results

This directory preserves the primary results that the secondary workflow uses to check a new execution. It contains six CSV exports, 16 analysis tables, ten figures in PDF and PNG formats, and provenance. The [publication data](../publication/README.md) contain the results used in the revised article, including the [primary runtimes reported in the supplement](../publication/data/primary/runtime_summary.csv). The learning algorithms, evaluation rules and dependency specifications match those used in the study. The source annotation record verifies the connection between the documented Python files and the executed source checksums. The separate reproduction run checked the same seeds and protocol. Its results are evidence of reproducibility, not additional observations for inference.

## Main findings

The primary estimate is $\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$. The two estimated changes compare C3 with C1 for basic strategy and the learner, respectively. A positive estimate means that basic strategy gained more from the additional actions. The table below reports the mean of the 20 seed estimates and its marginal 95% Student-$t$ confidence interval. Units are net payoff per dealt round relative to one initial unit wager.

| Learner | Independent card draws | Finite six-deck shoe |
|:---|---:|---:|
| First-visit MC | 0.0155 [0.0112, 0.0198] | 0.0125 [0.0059, 0.0191] |
| Off-policy MC | 0.0305 [0.0238, 0.0371] | 0.0317 [0.0258, 0.0376] |
| SARSA | 0.0229 [0.0179, 0.0279] | 0.0228 [0.0156, 0.0299] |
| Q-learning | 0.0263 [0.0217, 0.0309] | 0.0253 [0.0200, 0.0307] |
| DQN | 0.0233 [0.0189, 0.0278] | 0.0214 [0.0161, 0.0268] |
| PPO | 0.0354 [0.0302, 0.0406] | 0.0316 [0.0253, 0.0379] |

All 12 estimates are positive. For each of the three tests (one-sample $t$, exact sign-flip and exact sign), Holm adjustment over the 12 primary comparisons gives an adjusted $p$-value below 0.05 for every comparison. The table reports marginal 95% intervals. [Primary estimates and test results](tables/capital_gamma_summary.csv) The [statistical analysis guide](../docs/STATISTICAL_ANALYSIS.md) states the assumptions of each test. Seed identifiers 1001 through 1020 are the independent units.

With the base observation, first-visit MC had the highest mean final C3 return among the six learners in both dealing models. All six running-count interaction estimates were negative. PPO's negative interaction was supported by the Holm-adjusted $t$ and sign-flip tests, but not by the adjusted sign test. The remaining five interactions were not significant under any of these adjusted tests. This result concerns the change from C1 to C3 under a fixed training budget. It does not establish that a running count is unhelpful for all policies or budgets.

In this frozen reference execution, the recorded task durations sum to 21.62 hours, including 17.97 hours of training. In the primary execution used for Supplementary Table S16, the corresponding totals are 22.14 and 18.34 hours. Each total adds times across tasks. Parallel elapsed time, queueing, preparation and finalization have a different scope. [Frozen reference runtimes](tables/runtime_summary.csv) · [Runtimes for Table S16](../publication/data/primary/runtime_summary.csv)

## Coverage

| Export | Rows | Meaning of one row |
|:---|---:|:---|
| [run_results.csv.gz](exports/run_results.csv.gz) | 1,320 | One completed learner or reference-policy task |
| [learning_curves.csv.gz](exports/learning_curves.csv.gz) | 19,200 | One evaluation checkpoint within one learned task |
| [diagnostic_summary.csv.gz](exports/diagnostic_summary.csv.gz) | 720 | One base-observation learned task's paired diagnostic |
| [diagnostic_state_cells.csv.gz](exports/diagnostic_state_cells.csv.gz) | 844,700 | One visited diagnostic state/action cell within one task |
| [opening_first_action_summary.csv.gz](exports/opening_first_action_summary.csv.gz) | 360 | One independent-draw learned task's opening benchmark |
| [opening_first_action_states.csv.gz](exports/opening_first_action_states.csv.gz) | 102,000 | One opening state within one benchmarked task |

The task counts are 720 base-observation learned tasks (6 learners × 3 action settings × 2 dealing models × 20 seeds), 360 reference evaluations (3 policies × 3 action settings × 2 dealing models × 20 seeds), and 240 count-observation learned tasks (6 learners × 2 action settings × 1 finite-shoe model × 20 seeds). The 960 learned tasks each have 20 learning-curve records. Opening benchmarks evaluate 260 states in C1, 260 in C2, and 330 in C3 for each learner and seed. This gives 6 × 20 × (260 + 260 + 330) = 102,000 opening-state records.

## Read and verify the data

From the repository root, use:

```bash
python scripts/verify_results.py
python scripts/verify_results.py --extract-to study_runs/published_exports
```

The first command checks the public-file checksums, the 37 executed source/configuration checksums, and the decompressed CSV checksums. The second performs the same checks and extracts all six CSV files into a new directory. Both use the Python standard library. The checker reads the recorded comparison outcome. It does not repeat the original fitted-model comparison, because the model files are not part of this compact repository.

The following example reads first-visit MC returns in C3 with the base observation. It prints one row for each combination of dealing model and seed (40 rows).

```python
import csv
import gzip

with gzip.open("results/exports/run_results.csv.gz", "rt", newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        if (
            row["agent"] == "mc"
            and row["condition"] == "hit_stand_double_split"
            and row["observation_mode"] == "hidden"
        ):
            print(row["deck"], row["seed"], row["mean_return"])
```

CSV fields are comma-separated UTF-8 text. Empty numerical cells denote a quantity that is unavailable or inapplicable, not zero. For example, an action-use ratio is missing when an action had no legal opportunities. Some source identifiers differ from the display labels used in the manuscript:

| Field | Stored value | Interpretation |
|:---|:---|:---|
| `condition` | `hit_stand` | C1: hit and stand |
| `condition` | `hit_stand_double` | C2: hit, stand, and double |
| `condition` | `hit_stand_double_split` | C3: hit, stand, double, and split |
| `deck` | `infinite` | Independent card draws |
| `deck` | `finite_6deck` | Finite six-deck shoe |
| `observation_mode` | `hidden` | Base observation, without the public count |
| `observation_mode` | `running_count` | Base observation plus the five-level public Hi-Lo count |
| `agent` | `mc`, `off_policy_mc`, `sarsa`, `q_learning`, `dqn`, `ppo` | First-visit MC, off-policy MC, SARSA, Q-learning, DQN, PPO |
| `agent` | `random_legal`, `threshold_17`, `basic_strategy_s17` | Random legal play, stand at 17, basic strategy |

`mean_return` is total net payoff divided by dealt rounds. `return_per_total_wager` has a different denominator and should not replace it. `delta_learner`, `delta_basic`, `capital_gamma`, and `count_interaction` contain estimates, with the corresponding hats in the manuscript. See [notation](../docs/NOTATION.md) for their formulas. `paired_payoff_difference` fields refer to the signed difference between the basic-strategy first action and the learned first action with basic-strategy continuation. The finite-shoe diagnostic concerns the current round. The exact opening benchmark instead uses optimal continuation and measures first-action choice, not the return of the complete learned policy.

## Analysis tables

| Files in `tables/` | Contents |
|:---|:---|
| [capital_gamma_by_seed.csv](tables/capital_gamma_by_seed.csv), [capital_gamma_summary.csv](tables/capital_gamma_summary.csv) | Primary C3-versus-C1 contrast and inference |
| [action_step_by_seed.csv](tables/action_step_by_seed.csv), [action_step_summary.csv](tables/action_step_summary.csv) | All three contrasts (C2 minus C1, C3 minus C2 and C3 minus C1), including the learner and basic-strategy changes in the seed-level file |
| [count_interaction_by_seed.csv](tables/count_interaction_by_seed.csv), [count_interaction_summary.csv](tables/count_interaction_summary.csv) | Change in the C3-versus-C1 learner improvement with the count |
| [descriptive_performance.csv](tables/descriptive_performance.csv) | Final policy returns by condition and observation |
| [learning_curve_summary.csv](tables/learning_curve_summary.csv) | Mean returns and intervals at training checkpoints |
| [diagnostic_seed_summary.csv](tables/diagnostic_seed_summary.csv) | Agreement and paired-payoff diagnostics summarized across seeds |
| [diagnostic_decision_type_by_seed.csv](tables/diagnostic_decision_type_by_seed.csv), [diagnostic_decision_type_summary.csv](tables/diagnostic_decision_type_summary.csv) | Diagnostic contributions by decision type |
| [action_opportunity_by_seed.csv](tables/action_opportunity_by_seed.csv), [action_opportunity_summary.csv](tables/action_opportunity_summary.csv) | Double and split choices, legal opportunities, and their ratios |
| [opening_first_action_by_seed.csv](tables/opening_first_action_by_seed.csv), [opening_first_action_summary.csv](tables/opening_first_action_summary.csv) | Exact first-action benchmark results |
| [runtime_summary.csv](tables/runtime_summary.csv) | Primary task-component durations |

## Figures

Each primary figure is available as a vector PDF and a PNG. All ten PNGs match the original analysis hashes. The ten distributed PDFs omit creation and modification dates. The [figure checksum record](../publication/records/output_source_changes.json) pairs each original PDF hash with its distributed hash.

| Figure | PDF | PNG |
|:---|:---:|:---:|
| Primary contrast | [PDF](figures/capital_gamma.pdf) | [PNG](figures/capital_gamma.png) |
| Final returns, independent card draws | [PDF](figures/condition_performance_infinite.pdf) | [PNG](figures/condition_performance_infinite.png) |
| Final returns, finite six-deck shoe | [PDF](figures/condition_performance_finite_6deck.pdf) | [PNG](figures/condition_performance_finite_6deck.png) |
| Learning curves, independent card draws | [PDF](figures/learning_curves_infinite.pdf) | [PNG](figures/learning_curves_infinite.png) |
| Learning curves, finite six-deck shoe | [PDF](figures/learning_curves_finite_6deck.pdf) | [PNG](figures/learning_curves_finite_6deck.png) |
| Running-count learning curves | [PDF](figures/running_count_learning_curves.pdf) | [PNG](figures/running_count_learning_curves.png) |
| Running-count interaction | [PDF](figures/running_count_interaction.pdf) | [PNG](figures/running_count_interaction.png) |
| Paired decision diagnostics | [PDF](figures/decision_diagnostics.pdf) | [PNG](figures/decision_diagnostics.png) |
| Use of double and split when legal | [PDF](figures/added_action_use.pdf) | [PNG](figures/added_action_use.png) |
| Exact first-action gap | [PDF](figures/opening_first_action_gap.pdf) | [PNG](figures/opening_first_action_gap.png) |

After installation, redraw the figures from the distributed tables with:

```bash
blackjack-figures --table-dir results/tables --figure-dir study_runs/redrawn_figures
```

The [figure guide](../docs/FIGURES.md) identifies the source tables and quantities. The published PDFs omit creation and modification dates. Their sources, original and distributed checksums are documented in the [output record](../publication/records/output_source_changes.json). Font rendering can vary across platforms. Save redrawn files outside this directory to preserve the distributed files covered by its manifest.

## Reproducibility

The [SeaWulf comparison record](provenance/reproduction-comparison.json) reports `PASS`. Both complete runs passed artifact verification for 1,320 tasks, 720 diagnostics, and 360 opening benchmarks, with zero missing or invalid required artifacts. The comparison checked:

- Identical frozen protocols, source hashes, and installed software records.
- Exact scientific values in all six exports and all 15 scientific analysis tables, with numerical tolerance zero. CSV row order was not part of this comparison.
- Exact scientific contents of all 1,320 task checkpoints.
- Exact contents of 640 tabular models and exact equality of tensor values in 320 neural models, including the serialized optimizer state where present.

The comparison used the numerical figure inputs. It allowed rendered PDF and PNG bytes, task times, scheduler job identifiers, hostnames and serialized model-container bytes to differ. The runtime table in this directory describes the frozen reference execution. The repeated run is not treated as another independent sample. Exact reproducibility was demonstrated for the recorded setup, not for arbitrary versions or platforms.

The [environment record](provenance/environment.json) lists Python 3.12.14, CPU PyTorch 2.14.0, all installed distribution versions, and the Linux platform. Per-task exports identify the AMD EPYC 7643 CPU and the actual thread and execution settings. Software versions remain part of the record because they are required for reproducibility.

To repeat the full comparison, first generate and finalize two separate complete runs using the [execution guide](../docs/SEAWULF.md). After both finalization jobs have completed successfully, run the following on an allocated compute node in the study environment:

```bash
python scripts/compare_blackjack_runs.py \
  --baseline /absolute/path/to/primary \
  --repeat /absolute/path/to/reproduction \
  --expected-account YOUR_SLURM_ACCOUNT \
  --report /absolute/path/to/records/reproduction-comparison.json
```

The report path must be outside both run directories. A submitted finalization job is not sufficient: both jobs must have finished, and both directories must contain their verified exports and analysis outputs. The command reads existing results and does not train or modify policies. The recorded report identifies the script executed on SeaWulf by its checksum. The public comparison command performs the same scientific checks, and `manifest.json` records both file identities.

## Provenance and distribution scope

| File | Purpose |
|:---|:---|
| [manifest.json](manifest.json) | Checksums for this public package, decompressed exports, original export hashes, and a record of metadata redactions |
| [provenance/source_sha256.json](provenance/source_sha256.json) | The 37 executed package, dependency, and Slurm source checksums |
| [provenance/source_annotations.json](provenance/source_annotations.json) | Text annotations used to reconstruct and verify the executed Python source |
| [provenance/analysis_manifest.json](provenance/analysis_manifest.json) | Original primary-analysis settings and hashes, with the private executable path redacted |
| [provenance/export_manifest.json](provenance/export_manifest.json) | Original primary export and raw-artifact hashes |
| [provenance/environment.json](provenance/environment.json) | Recorded software environment, with the private executable path redacted |
| [provenance/reproduction-comparison.json](provenance/reproduction-comparison.json) | Successful complete-run comparison with personal paths and account names redacted |

Public environment records retain the interpreter version and compiler, with the original build string identified by its SHA-256 digest. Comparison reports omit their creation time. The original manifests retain their original run-relative paths. For example, their `analysis/tables/` and `analysis/figures/` paths correspond to `results/tables/` and `results/figures/` in this repository. The public `manifest.json` records the actual distributed paths and hashes. Gzip is lossless. Five exports decompress to their exact original bytes. In `run_results.csv`, only the private `slurm_job_account` values have been blanked. The field remains in the schema, and every scientific value and recorded task duration is preserved. No numerical results were edited.

The public package includes all supplied exports, analysis tables, and figures. It does not include the complete raw run directories, fitted-model files, task checkpoint JSON files, frozen exact-oracle files, or scheduler logs. Repeating the fitted-model comparison requires two complete, finalized run directories. The saved report records the comparison performed on SeaWulf. A checksum report alone is not a substitute for access to the original model files.

Do not pass this compact results directory to `blackjack-analyze --run-dir`. That command requires the complete prepared run and intentionally verifies its frozen source, software, and protocol before analysis. Readers can inspect all exported data, redraw every supplied figure, and retrain the study using the source and documented protocol. The MIT license at the repository root applies to this distribution.

## Source annotations and execution identity

The published Python source includes explanatory annotations. The [annotation record](provenance/source_annotations.json) links these files to the exact source checksums recorded during execution. The [output record](../publication/records/output_source_changes.json) separately identifies changes to file metadata, log formatting and verification. The verifier reverses those edits in memory, then checks the earlier prose annotations against the original source digests. The prose check requires identical Python syntax and tool directives. Dependency specifications, random streams, learning updates and numerical calculations are unchanged.

A prepared run directory remains tied to its exact source files. Keep that checkout when verifying or resuming a completed cluster run. Use a newly prepared directory for a fresh execution from the public repository. The supplied result tables and figures can be used directly without training.
