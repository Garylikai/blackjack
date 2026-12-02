# Secondary blackjack experiments

This workflow separates three questions. Does more training change the benefit a learner obtains from Double and Split? Does a player benefit from knowing which split hand is active and how many hands remain? Does giving a tabular learner an additional category affect return even when the category comes from an unrelated shoe? The original comparison and its prespecified statistical tests are unchanged. This directory adds matched secondary comparisons, action-exposure records, fixed-hand probes, and descriptive analyses. The [publication data](../publication/README.md) contain the six primary exports, 16 primary analysis tables, 27 secondary analysis tables, publication displays and execution records. The [frozen reference data](../results/README.md) supply the scientific anchors checked by this workflow. A new execution writes to its own directory.

| Task | Learners and settings | Tasks | What changes |
| --- | --- | ---: | --- |
| Tabular model audit | Four tabular learners, all original fits | 640 | Read saved state–action values, decisions and updates. Reevaluate the original policy and check the result. For SARSA and Q-learning with the base observation, also evaluate the reverse tie order. |
| Neural training replay | DQN and PPO, all original fits | 320 | Record training observations and optimizer steps without changing the original policy. Compare the reconstructed policy and optimizer tensors and final evaluation with the original. |
| Longer training | First-visit MC, DQN and PPO; C1 and C3; both dealing models | 240 | Train for 1,000,000 decisions. Keep the DQN exploration decay at 20,000 decisions and PPO rollouts at 1,600 decisions. |
| Public split-hand information | First-visit MC and SARSA; C3; independent draws | 40 | Append the zero-based active-hand index and number of unfinished hands following it. No dealer information, partial payoff or pending card values are added. |
| Unrelated count | First-visit MC; C1 and C3; finite six-deck shoe | 40 | Append a five-level count from a separate game. Compare with both the original base and real-count policies. |
| DQN exploration | C1 and C3; independent draws | 40 | Extend the decrease from 1.00 to 0.05 over the first 100,000 decisions instead of 20,000; keep the 200,000-decision budget. |
| PPO exploration | C1 and C3; independent draws | 40 | Change the entropy coefficient from 0.00 to 0.01; keep the other settings and the 200,000-decision budget. |
| Off-policy MC exploration | C2 and C3; both dealing models | 80 | Decrease the behavior-policy exploration probability linearly from 0.15 on the first decision to 0.05 on decision 200,000. The original value is 0.10 throughout. |

The manifest contains 1,440 tasks: 640 audits without fitting, 320 instrumented training replays, and 480 fits with a changed setting. Each planned task group covers seeds 1001–1020. A final policy evaluation uses 20,000 dealt rounds. For the opening-specific importance-weight summaries in Supplementary Table S15, the effective-sample-size median uses the alternative-schedule fits with an update at that opening and action. Tabular training completes a round that straddles its decision budget; the actual count is recorded. At the longer budget, the workflow also evaluates policies for 2,000 rounds at each of five planned checkpoints, recording the actual decision at evaluation. The 200,000-decision checkpoint of each of the 240 longer fits must match the original fit at that checkpoint, including the evaluation seed, the actual decision count and every exported scientific measure from those 2,000 rounds. All five checkpoints must use their assigned evaluation seed, use the same set of measurements and record 2,000 evaluation rounds. The final checkpoint must reach the completed training budget. The primary contrast uses a separate final evaluation of 20,000 rounds.

The unrelated count comes from a second six-deck game with the same penetration and Hi-Lo thresholds. Its player hits below 17 and stands otherwise. A separate named stream supplies its cards. The learner sees the next bin from this game at each actual player decision. Neither real card identities nor actual shuffle boundaries are used to generate the sequence. Training and evaluation use distinct streams. An unrelated shoe produces persistent labels; its bin frequencies and persistence need not match those of the real shoe exactly. Check the exported frequency, transition and joint counts before interpreting this control. A return decrease with an unrelated feature supports a cost from partitioning experience; it does not show that partitioning explains the full real-count interaction or a neural policy's behavior.

The tie comparison reverses the priority only among updated legal entries the original numerical rule treats as tied. It leaves the learned values and threshold-17 fallback unchanged. On the original trajectory, both tie rules are scored at the same decisions. The output counts basic strategy choosing Hit while the learner chooses Stand, and the opposite disagreement, separately. A second evaluation lets the reversed rule determine the decisions encountered. Its return includes the effects of those later visits.

For DQN, training records distinguish uniform sampling before learning begins, subsequent random exploration, and greedy choices. For each source, the table reports how often an action was legal at those decisions and how often it was chosen. PPO samples from its masked action distribution, so no random-versus-greedy classification is assigned to PPO. Each neural record must contain every legal action at the six specified hands, separately in each count bin when the count is observed. PPO probabilities must sum to one over legal actions. The training counts for a probe include every visit with the same learner observation. For example, the hard 11 probe against a dealer 6 counts both a hand of 5 and 6 and a hand of 4 and 7 when their other observed features agree. These counts and fitted scores describe exploration and preference; neither establishes why a policy rarely chooses Double. For off-policy MC, a selection and a backward update are distinct events. Historical models retain both counts, but not cumulative importance weights. The alternative-schedule fits also report the sum and squared sum of update weights and their descriptive effective sample size. Each state–action pair that received an update must have a weight record, and its reported effective sample size is checked against the two sums.

The independent opening audit compares the implemented reference with the stored maximizing actions in 260 C1, 260 C2 and 330 C3 opening observations. For the six-deck shoe, the C3 audit compares the implemented policy with the [fixed six-deck S17 chart](https://www.blackjackinfo.com/files/Blackjack-School/BasicStrategyDecisionChart.pdf) at 54 unordered two-card value combinations that are not naturals, each against ten dealer upcards. For C1 and C2, it checks the same 540 openings in each setting against an independent implementation of the study’s rules for unavailable actions. The output distinguishes chart agreement from the two restricted-policy checks. It also checks the configured simulator rules separately. An opening chart does not validate payouts, shuffling, or optimal play given the remaining shoe. The original 880-decision audit and the separate optimal-continuation benchmark remain available in the primary study.

## Run on SeaWulf

Use an unpacked copy of this repository, a separate run directory, and the working CPU environment described in [the SeaWulf guide](../docs/SEAWULF.md). Run the controller from a persistent shell on a Milan login node. The controller submits the computing work to Slurm. Supply the authorized Slurm account explicitly. The personal paths below are shell variables for the user to set; the scripts do not assume an account, username, or project.

```bash
module load slurm
export BLACKJACK_SLURM_ACCOUNT='your_project_account'
export BLACKJACK_PYTHON='/absolute/path/to/the/tested/venv/bin/python'
export BLACKJACK_MODULES='slurm'  # If needed, include the same Python module used for that environment.
cd /absolute/path/to/blackjack
export PYTHONPATH="$PWD/src:$PWD"
"$BLACKJACK_PYTHON" -m followup plan
```

Choose one mode. **Fresh** runs the complete original study before the secondary experiments. The primary output path must not already exist, except when resuming the same controller. The two output directories must be separate from each other and outside the checkout. Do not overwrite a previous run.

```bash
primary=/absolute/path/to/runs/primary_new
secondary=/absolute/path/to/runs/secondary_new
mkdir -p "$secondary/logs"
set -o pipefail
bash followup/submit.sh fresh "$primary" "$secondary" 2>&1 | tee -a "$secondary/logs/controller.log"
```

**Reuse** reads a completed primary run, including its protocol, 960 fitted models, six uncompressed CSV exports, finalized primary tables and figures, and both manifests identifying the export and analysis files. It does not write to that run. The compact public results archive alone cannot supply the fitted models.

```bash
primary=/absolute/path/to/completed_primary
secondary=/absolute/path/to/runs/secondary_new
mkdir -p "$secondary/logs"
set -o pipefail
bash followup/submit.sh reuse "$primary" "$secondary" 2>&1 | tee -a "$secondary/logs/controller.log"
```

Preflight checks the environment, verifies the frozen primary reference under `results/`, and runs the primary and secondary test suites. Preparation then compares the scientific columns of all six primary exports against the released records, retaining all seeds and duplicate row multiplicities. Historical comparison excludes timing, serialization metadata and specified cluster bookkeeping. It is distinct from the stricter original same-setup comparison. Preparation reads all 960 fitted primary models and checks their file hashes before releasing secondary tasks. It also verifies the 36 primary analysis files against their own manifest and the inputs used to produce them. A discrepancy stops submission before the secondary arrays. Six full-scale pilot tasks exercise neural replay, longer neural training, and the new observations. They are real manifest tasks, and their verified results are reused. Arrays run in groups of at most 40, with one CPU per task. Primary tasks default to one hour and 6 GiB; secondary tasks default to two hours and 6 GiB. These are resource requests, not measured durations. Use `BLACKJACK_FOLLOWUP_TIME`, `MAX_CONCURRENT`, and `ARRAY_TASKS_PER_JOB` to adapt requests to local limits. See the [queue guide](https://rci.stonybrook.edu/docs/queue-selection-guide).

```bash
tail -n 40 "$secondary/logs/controller.log"
squeue -u "$USER"
# Run this on an allocated compute node if using the CLI independently.
"$BLACKJACK_PYTHON" -m followup verify --run "$secondary"
```

A successful controller ends with the path to `analysis/complete.json`. This record is written only after all 1,440 tasks have been validated and the analysis has finished. Scheduler completion alone is insufficient. An interrupted task restarts. Completed tasks are checked before reuse. If preparation stops before writing the plan, the same command can finish it when the partial inputs agree and no task outputs are present. If an array fails, inspect its error log and accounting record, fix the cause, and use the same command to resume. When a fresh run resumes after primary finalization, it verifies the completed primary run before continuing with secondary work. Preserve the frozen checkout for verification. A change to the secondary code or planned settings requires a new secondary directory; figures and manuscript text can be revised separately using the verified tables. Never delete the submitted study to make room for a new run.

The primary comparison with the frozen reference is exact. Matching seeds and package versions on another processor does not ensure identical neural training. If a primary result differs, the controller stops before the secondary fits. For the results reported in the article, the [publication package](../publication/README.md) supports verification and redrawing without retraining.

## Independent repeat and return package

For a complete second execution, use `fresh` again with two new output paths and identical code, scientific settings, Python environment, and array mapping. Do not pool the repeat with the first run. The existing primary comparator and the new secondary comparator serve different purposes. Run the following commands on an allocated compute node, from the same checkout, after both finalizations. The report path must be new for the secondary comparison.

```bash
repeat_primary=/absolute/path/to/runs/primary_repeat
repeat_secondary=/absolute/path/to/runs/secondary_repeat
"$BLACKJACK_PYTHON" scripts/compare_blackjack_runs.py \
  --baseline "$primary" --repeat "$repeat_primary" --expected-account "$BLACKJACK_SLURM_ACCOUNT" \
  --report /absolute/path/to/records/primary_repeat.json
"$BLACKJACK_PYTHON" -m followup compare \
  --run "$secondary" --repeat "$repeat_secondary" --report /absolute/path/to/records/secondary_repeat.json
"$BLACKJACK_PYTHON" -m followup.bundle \
  --run "$secondary" --output /absolute/path/to/blackjack_manuscript_results.zip
```

The secondary comparator checks all scientific task records, every new fitted tabular model, the policy and optimizer tensors of newly fitted neural models, and the derived scientific CSVs. The two executions must use distinct primary run directories. The comparator also checks CPU model, device, software versions, thread settings and array-task mapping; it excludes timings, job identifiers and rendered figure bytes. The return ZIP includes the verified primary tables and figures and the secondary tables and figures from the **first** execution. It does not include trained models. Keep both complete run directories on SeaWulf. Share the two comparison reports separately. Finalization, verification, comparison and packaging require the complete set of secondary outputs: 27 data tables and four figures, each in PDF and PNG format.

## Use the outputs

| Question | Files in the secondary `analysis/` directory |
| --- | --- |
| What changed with more decisions? | `action_gains_by_seed.csv`, `seed_summary.csv`, `long_learning_curve.csv`, `long_curve_summary.csv`, `budget_effect` and `long_learning_curves` (PDF and PNG) |
| What changed with more public split-hand information or with an unrelated count? | `seed_estimates.csv`, `seed_summary.csv`, `observation_controls.pdf` and `.png` |
| How much training experience was available? | `run_details.csv`, `training_totals.csv` (tabular), `training_exposure.csv` (early/later for instrumented fits), `training_probe_counts.csv`, `training_cells.csv.gz`, `neural_training_states.csv.gz` |
| How often did DQN choose Double during random exploration or greedy play? | `neural_action_selection.csv` (counts by action, selection source and training phase; PPO policy samples are labeled separately) |
| What did the neural policies learn at specified hands? | `neural_probes.csv` (legal-action Q values or masked PPO probabilities, chosen action, cards and count bin) |
| How do actual tabular selections compare with value updates? | `training_probe_counts.csv`, `training_cells.csv.gz`, `importance_weights.csv.gz` (alternative off-policy schedule only) |
| Did the real and unrelated features produce comparable categories? | `training_bin_coverage.csv`, `feature_bin_visits.csv`, `training_bin_visits.csv`, `training_bin_transitions.csv`, `real_and_unrelated_bins.csv`, `evaluation_feature_bins.csv` |
| How much did evaluation tie order matter? | `tie_evaluation.csv` (returns and ties), `tie_reversals.csv` (both directions of Hit/Stand disagreement on matched decisions and on the alternative trajectory), and `seed_summary.csv` (paired changes) |
| Which primary results belong together in the main text? | `primary_returns_and_action_use.csv`, `count_sign_magnitudes.csv`, `paired_and_direct_returns.csv`, `paired_and_direct_returns.pdf` and `.png` |
| Which reference openings and analysis outputs were verified? | `reference_openings.csv` contains the opening audit. `complete.json` records the validated analyses and tasks. |

Individual secondary task records are under `records/` in the full run directory. The comparison commands above write the two repeat reports to the paths supplied with `--report`. The public copies of both reports are in [publication/records](../publication/records/).

In `action_gains_by_seed.csv`, every row compares C3 with C1 and is labeled `C3_minus_C1`. The alternative off-policy MC schedule compares C3 with C2; its contrasts are labeled `C3_minus_C2` in `seed_estimates.csv` and `seed_summary.csv`. For a C3-versus-C1 comparison, `delta_learner` estimates the learner’s C3 return minus its C1 return, `delta_basic` estimates the same difference for basic strategy, and `capital_gamma` stores $\widehat{\varGamma}=\widehat{\varDelta}_B-\widehat{\varDelta}_L$, the estimate of $\varGamma$. The count interaction compares the learner's C3-minus-C1 change with the feature against that change with the base observation. A decline in absolute returns under both settings need not imply a negative interaction. Summary intervals are descriptive, marginal 95% Student $t$ intervals across 20 seed estimates or 20 within-seed differences. They are not simultaneous intervals or new confirmatory tests. Structurally unavailable actions have no conditional use rate. With independent draws, the sum of the paired differences divided by all diagnostic rounds estimates the basic-strategy return minus the learned-policy return per round. With the finite shoe, the paired simulations end at the close of the current round. Do not treat either diagnostic as the exact opening gap under optimal continuation.

`design.py` defines the grid. `observations.py`, `tabular.py`, and `neural.py` implement the secondary observation encodings, fits, and probes. `storage.py` and `workers.py` freeze inputs, verify source and model identities, and write validated tasks. `reference.py`, `analysis.py`, and `figures.py` audit the reference and generate outputs. `outputs.py` lists the tables, figures and required control checks used to certify a complete analysis. `job.slurm` performs individual compute stages; `submit.sh` schedules them. The original simulator, learners, analysis and Slurm scripts remain in their respective directories.
