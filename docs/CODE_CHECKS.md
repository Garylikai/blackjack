# Code checks

Software checks investigate whether the implementation follows its intended rules and protocol. They do not estimate policy performance for publication. Run them from the repository root after installing the development dependencies. On SeaWulf, use an allocated compute node for the complete check and short training workflow, as described in [the cluster guide](SEAWULF.md).

## Regression tests

Run from the repository root. Test discovery includes `tests/`, `followup/`, and `publication/`. The formal Slurm preflight runs the primary and secondary experiment suites. The publication tests also check that a modified, missing, or unrecorded execution source is rejected.

```bash
python -W error -m pytest -q -p no:cacheprovider
```

The files in `tests/` contain checks for specific cases. They cover game payouts, splits and aces, finite-shoe accounting, observations and legal actions, learner updates, independent random streams, paired diagnostics, exact opening values, statistical calculations, artifact corruption, plotting, and Slurm submission. Scheduler tests use a simulated `sbatch` command and submit no real jobs. The secondary tests in `followup/test_followup.py` check the additional observations, action counts, learning-curve checkpoints, tie rules, chart restrictions and required analysis files. They check that missing probe actions, incorrect PPO probabilities, incomplete importance weights and damaged primary models are rejected. They also exercise the submission order, failure handling and restart behavior with a simulated scheduler. Artificial records test the analysis without supplying study results.

Some methods may appear unused in an editor because a dependency calls them. Gymnasium calls `render`, and Stable-Baselines3 calls the learner and callback methods it defines. Those interfaces are necessary even without a direct call in the same Python file. A leading underscore marks an internal helper and does not imply that it is unused. For example, `_write_rows` is shared by the export and analysis modules.

## Four command-line checks

| Command | What it checks |
|:---|:---|
| `python scripts/audit_reference_policy.py` | Compares 880 non-pair reference decisions with an independent expected-payoff calculation, using a numerical tolerance of 1e-12 |
| `python scripts/audit_simulator.py` | Plays randomized rounds in every formal action setting and dealing model, checking legal actions, payouts, completed hands, and finite-shoe accounting |
| `python scripts/smoke_workflow.py` | Runs 18 small learner tasks and six reference tasks, saves and reloads fitted policies, reproduces evaluation records, and checks diagnostic artifacts |
| `python scripts/verify_code.py` | Runs all three regression suites, syntax checks, linting, type checking, reference and simulator checks, short workflow, shell checks, and isolated package build |

The reference command writes `reference_policy_audit.csv` by default. This engineering report is excluded from Git and contains no learned-policy results.

An audit here means a repeatable inspection of software behavior. The reference check uses a calculation separate from the simulation engine. The simulator check verifies relationships that must hold in every sampled round. The short workflow checks that training, evaluation, saving, loading, and diagnostics work together. The full check assembles these into one command. It checks Python syntax in memory, runs the primary, secondary and publication tests, checks the shell syntax of all five submission and worker scripts, and builds the wheel from a temporary copy so the checkout can remain read-only. The wheel installs the primary Python package. Formal primary commands that check source identity also need the matching unpacked checkout, including the dependency specifications and three primary Slurm scripts. Run those commands and the secondary workflows from the repository root.

The source has no code-coverage exclusions. The directive `# noqa: F401` suppresses an unused-import warning where a test imports an optional dependency to check its availability. The directive `# type: ignore[assignment]` suppresses a specific static typing error, for example when an unavailable optional module is represented by `None` or an engine snapshot crosses a typed interface. Other `type: ignore` codes identify the corresponding local typing exception. These directives do not change Python execution. Removing them can make linting or type checking fail.

## Formal-result verification

`blackjack-study check-setup --run-dir RUN_DIR` is a lightweight check of the frozen protocol, source, software, exact-table file hashes, and the `protocol/tasks.jsonl` task manifest. It performs no training or exact-value calculation. The submission helper uses it before requesting jobs.

`blackjack-study verify --run-dir RUN_DIR` checks the outputs of actual study tasks. This is different from checking the software. It validates required files, source and software identity, model hashes, training budgets, evaluation seeds and sizes, learning-curve schedules, action counts and rates, diagnostic sums, opening benchmarks, and recorded neural execution settings. The default command fails when any required task or artifact is missing or invalid. With `--allow-incomplete`, the command can exit successfully while reporting missing tasks or invalid checkpoints, diagnostics or opening benchmarks. Inspect the `missing_*` and `invalid_*` counts when using this progress report. Use the default command to verify a completed run.

Passing a software check does not substitute for completing and verifying the formal study. Repeat selected DQN and PPO training on the actual cluster with the same seeds, source, dependencies, CPU execution, and thread settings before submitting all tasks. Compare fitted parameters and numerical evaluation records rather than wall-clock times or compressed-file timestamps.

## Abbreviations used in the code

MC means Monte Carlo. TD means temporal-difference learning. SARSA is named for its state, action, reward, successor-state, and successor-action update. DQN means deep Q-network. PPO means proximal policy optimization. SB3 means Stable-Baselines3, the library that supplies the neural algorithm implementations. S17 means the dealer stands on soft 17. DAS means double after split is allowed.

## Python and model archive compatibility

The study used Python 3.12.14. Both the package metadata and the import check require Python 3.12.9 or later within the 3.12 series.

`python scripts/smoke_workflow.py --serialization-only` checks DQN and PPO archive saving and loading for the base and running-count observations. It compares every saved policy parameter exactly and performs no training. The full `verify_code.py` command runs this check before the regression suite and longer numerical checks. The integration check verifies trained-policy replay.

## Published data and complete-run comparison

For the data used in the article, run `python -m publication.verify` from the repository root. It checks the publication data, execution-source identities and recorded repeat outcomes. See the [publication guide](../publication/README.md) for its scope.

For the frozen primary reference under `results/`, run `python scripts/verify_results.py`. It checks the reference files, decompressed export hashes, source identities and the recorded comparison outcome. Its optional `--extract-to` argument writes the six reference exports to a new directory. Both commands use the Python standard library. Comparing fitted models requires the complete original run directories. [Reference data and source annotations](../results/README.md#source-annotations-and-execution-identity)

`python scripts/compare_blackjack_runs.py` compares two complete, finalized run directories. It checks scientific CSV contents, protocols, software records, task checkpoints, and fitted model contents. It requires the study environment and the complete raw artifacts from both runs. See [the results guide](../results/README.md#reproducibility) for the arguments, timing of this check, and completed study record.

## Writing conventions

Markdown prose uses one source line per paragraph. Lists, tables, equations, and fenced code blocks retain the line breaks required by their format. Python block comments and prose docstrings use complete sentences where possible. Keep a short sentence on one line and wrap a longer one at a natural phrase boundary. Start a second sentence on a new comment line when it explains a separate point. Inline comments are brief. Mathematical explanations use LaTeX enclosed in `$...$`, while code identifiers retain their literal spelling. A single space separates sentences. Tool directives keep their required syntax and position.

The annotation checks can also be run independently with `python -m unittest discover -s tests -p test_public_source.py`. They verify accepted comment changes and reject altered computations, missing tool directives, invalid annotation offsets, and source checksum mismatches.
